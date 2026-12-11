# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""有界 RL 训练入口；预检不加载语言模型，训练必须显式使用 --train。"""

import argparse
import copy
import hashlib
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from rl_checkpoint import (load_rl_checkpoint, restore_rng, save_rl_checkpoint,
                           sha256_file, write_json)
from rl_data import (RLRecDataset, collate_rl_batch, read_rl_records,
                     records_fingerprint, select_rl_records)
from rl_training import train_rl_step
from rl_master_optimizer import build_rl_optimizer
from rl_sft_aux import build_target_sid_paths
from sft_scheduler import build_sft_scheduler
from sid_constraints import build_sid_constraints


DEFAULTS = {
    "seed": 42, "max_train_examples": 128, "batch_size": 1,
    "optimizer_precision": "native",
    "sft_aux_weight": 0.0,
    "num_generations": 4, "max_steps": 32, "max_prompt_length": 512,
    "learning_rate": 1e-5, "weight_decay": 0.0, "beta": 0.001,
    "max_grad_norm": 0.3, "warmup_steps": 0, "save_every_steps": 32,
    "reference_sync_steps": 512, "reference_mix_alpha": 0.6,
    "keep_last_checkpoints": None,
    "device": "cuda", "dtype": "bfloat16", "expected_tokenizer_size": 152689,
    "expected_eos_token_id": 151643, "expected_newline_token_id": 198,
}
PATH_KEYS = {"train_file", "sid_index_file", "sft_checkpoint_dir", "sft_manifest_file", "output_dir"}
REQUIRED = PATH_KEYS | {"condition", "train_file_sha256", "sid_index_sha256"}
SOURCE_FILES = (
    "rl_data.py", "rl_checkpoint.py", "run_rl.py", "rl_training.py",
    "rl_generation.py", "rl_rewards.py", "rl_loss.py", "sid_constraints.py",
    "sft_data.py", "sft_scheduler.py",
    "rl_master_optimizer.py",
    "rl_sft_aux.py",
)


def validate_config(config):
    if not isinstance(config, dict) or REQUIRED - config.keys():
        raise ValueError(f"配置缺少字段：{sorted(REQUIRED - config.keys()) if isinstance(config, dict) else '不是字典'}")
    if config.keys() - (REQUIRED | DEFAULTS.keys()):
        raise ValueError(f"配置含未知字段：{sorted(config.keys() - (REQUIRED | DEFAULTS.keys()))}")
    result = {**DEFAULTS, **config}
    for key in ("batch_size", "num_generations", "max_steps", "max_prompt_length", "save_every_steps"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} 必须为正整数")
    if result["num_generations"] < 2:
        raise ValueError("候选数至少为 2")
    if isinstance(result["seed"], bool) or not isinstance(result["seed"], int) or result["seed"] < 0:
        raise ValueError("seed 必须为非负整数")
    warmup = result["warmup_steps"]
    if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup < result["max_steps"]:
        raise ValueError("warmup_steps 必须满足 0 <= warmup_steps < max_steps")
    for key, positive in (("learning_rate", True), ("weight_decay", False), ("beta", False), ("max_grad_norm", True), ("sft_aux_weight", False)):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} 必须是有限数值")
        if value < 0 or (positive and value == 0):
            raise ValueError(f"{key} 超出允许范围")
    for key in ("max_train_examples", "reference_sync_steps", "keep_last_checkpoints"):
        value = result[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"{key} 必须为正整数或 null")
    alpha = result["reference_mix_alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha <= 1:
        raise ValueError("reference_mix_alpha 必须满足 0 < alpha <= 1")
    if result["dtype"] not in ("float32", "bfloat16") or torch.device(result["device"]).type not in ("cpu", "cuda"):
        raise ValueError("当前入口只支持 CPU/CUDA 与 float32/bfloat16")
    if result['optimizer_precision'] not in ('native','fp32_master'):
        raise ValueError('optimizer_precision必须为native或fp32_master')
    if result['optimizer_precision']=='fp32_master' and result['dtype']!='bfloat16':
        raise ValueError('主权重精度对照必须保留BF16计算模型')
    for key in ("train_file_sha256", "sid_index_sha256"):
        value = result[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{key} 必须是小写 SHA256")
    return result


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in PATH_KEYS:
        if key in config:
            value = Path(config[key])
            config[key] = str(value if value.is_absolute() else (path.parent / value).resolve())
    return validate_config(config)


def tokenizer_sid_fingerprint(tokenizer, sid_index):
    entries = []
    for item in sorted(sid_index, key=int):
        sid = "".join(sid_index[item])
        path = tokenizer.encode(sid + "\n", add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(path) != 6 or tokenizer.decode(path, skip_special_tokens=True).strip() != sid:
            raise ValueError(f"商品 {item} 的 SID 路径或解码不一致")
        entries.append([item, path])
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def preflight(config, verify_weights=False):
    config = validate_config(config)
    if Path(config["train_file"]).name != "train.csv":
        raise ValueError("本项目 RL 入口只接受 train.csv，不接受 valid/test 数据")
    for field, hash_field in (("train_file", "train_file_sha256"), ("sid_index_file", "sid_index_sha256")):
        if sha256_file(config[field]) != config[hash_field]:
            raise ValueError(f"{field} 与配置的 SHA256 不一致")
    manifest = json.loads(Path(config["sft_manifest_file"]).read_text(encoding="utf-8-sig"))
    checkpoint = Path(config["sft_checkpoint_dir"])
    prefix = f"{config['condition']}/{checkpoint.name}/"
    initial_files = {
        key[len(prefix):]: value for key, value in manifest["files"].items()
        if key.startswith(prefix) and key[len(prefix):].split("/")[0] in ("model", "tokenizer")
    }
    if not initial_files or not any(key.endswith(".safetensors") for key in initial_files):
        raise ValueError("SFT 备份清单中缺少当前条件的模型和 tokenizer")
    for relative, expected in initial_files.items():
        file = (checkpoint / relative).resolve()
        if not file.is_relative_to(checkpoint.resolve()):
            raise ValueError("SFT 清单存在越界路径")
        if file.stat().st_size != expected["bytes"]:
            raise ValueError(f"SFT 文件大小不一致：{relative}")
        weight = relative.startswith("model/") and file.suffix in (".safetensors", ".bin")
        if (verify_weights or not weight) and sha256_file(file) != expected["sha256"]:
            raise ValueError(f"SFT 文件校验失败：{relative}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True,
                                              trust_remote_code=False)
    tokenizer.padding_side = "left"
    if len(tokenizer) != config["expected_tokenizer_size"]:
        raise ValueError("tokenizer 大小与配置不一致")
    if tokenizer.eos_token_id != config["expected_eos_token_id"] or tokenizer.pad_token_id is None:
        raise ValueError("EOS/pad 配置不一致")
    if tokenizer.encode("\n", add_special_tokens=False) != [config["expected_newline_token_id"]]:
        raise ValueError("换行编码不一致")
    model_config = json.loads((checkpoint / "model/config.json").read_text(encoding="utf-8"))
    if model_config["vocab_size"] != len(tokenizer):
        raise ValueError("SFT 模型词表与 tokenizer 不一致")
    if config["max_prompt_length"] + 6 > model_config["max_position_embeddings"]:
        raise ValueError("prompt 加完整回答超过模型上下文上限")
    sid_index = json.loads(Path(config["sid_index_file"]).read_text(encoding="utf-8"))
    trie, sid_to_item = build_sid_constraints(sid_index, tokenizer)
    if config['sft_aux_weight']>0:build_target_sid_paths(sid_to_item,tokenizer)
    if config["num_generations"] > len(sid_to_item):
        raise ValueError("候选数超过商品目录大小")
    token_fingerprint = tokenizer_sid_fingerprint(tokenizer, sid_index)
    all_records = read_rl_records(config["train_file"], sid_index)
    records = select_rl_records(all_records, config["max_train_examples"], config["seed"])
    dataset = RLRecDataset(records, sid_index, tokenizer, config["max_prompt_length"])
    lengths = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if not sample["input_ids"] or "labels" in sample:
            raise ValueError("RL 样本为空或混入 SFT labels")
        lengths.append(len(sample["input_ids"]))
    sample_batch = collate_rl_batch([dataset[index] for index in range(min(config["batch_size"], len(dataset)))], tokenizer.pad_token_id)
    if len(sample_batch["target_item_ids"]) != sample_batch["input_ids"].shape[0]:
        raise ValueError("批次的目标与历史数量不一致")
    source_root = Path(__file__).resolve().parent
    source_hashes = {name: sha256_file(source_root / name) for name in SOURCE_FILES}
    semantic_config = {key: value for key, value in config.items() if key not in PATH_KEYS}
    payload = {
        "config": semantic_config, "selected_records": records_fingerprint(records),
        "tokenizer_sid": token_fingerprint, "initial_files": initial_files, "sources": source_hashes,
    }
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = {
        "status": "preflight_passed", "condition": config["condition"],
        "all_train_records": len(all_records), "selected_train_records": len(records),
        "selected_records_sha256": payload["selected_records"],
        "first_selected_row_indices": [row["row_index"] for row in records[:8]],
        "catalog_size": len(sid_to_item), "tokenizer_size": len(tokenizer),
        "sid_path_tokens": 6, "max_encoded_prompt_length": max(lengths),
        "max_total_sequence_length": max(lengths) + 6,
        "weights_sha256_verified": bool(verify_weights), "loaded_language_model": False,
        "initial_files": initial_files, "fingerprint": fingerprint,
        "planned_optimizer_steps": config["max_steps"],
        "optimizer_precision": config['optimizer_precision'],
        "sft_aux_weight": config['sft_aux_weight'],
        "target_supervision_tokens_per_history": 6 if config['sft_aux_weight']>0 else 0,
        "working_model_dtype": config['dtype'],
        "master_parameter_dtype": 'float32' if config['optimizer_precision']=='fp32_master' else config['dtype'],
        "candidate_trajectories_upper_bound": config["max_steps"] * config["batch_size"] * config["num_generations"],
        "source_hashes": source_hashes,
    }
    return {"config": config, "report": report, "fingerprint": fingerprint,
            "dataset": dataset, "tokenizer": tokenizer, "sid_index": sid_index,
            "trie": trie, "sid_to_item": sid_to_item, "tokenizer_fingerprint": token_fingerprint}


def seed_execution(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_reference(model, ref_model, alpha):
    current = dict(model.named_parameters())
    reference = dict(ref_model.named_parameters())
    if current.keys() != reference.keys():
        raise ValueError("当前模型与参考模型参数结构不一致")
    with torch.no_grad():
        for name, parameter in reference.items():
            parameter.mul_(1 - alpha).add_(current[name], alpha=alpha)


def prune_rl_checkpoints(output_dir, latest_checkpoint, keep_last, fingerprint):
    """新检查点提交后，仅轮换本次输出目录内、相同指纹的旧检查点。"""
    if keep_last is None:
        return []
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError("keep_last_checkpoints 必须为正整数或 null")
    root = Path(output_dir).resolve(strict=True)
    latest = Path(latest_checkpoint).resolve(strict=True)
    if latest.parent != root:
        raise ValueError("最新检查点必须直接位于本次运行目录内")
    checkpoints = []
    for directory in root.glob("checkpoint-step*"):
        match = re.fullmatch(r"checkpoint-step(\d{6,})", directory.name)
        if not match:
            continue
        if directory.is_symlink() or directory.is_junction() or directory.resolve() != root / directory.name:
            raise ValueError("拒绝轮换链接或越界的检查点")
        manifest = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        step = int(match.group(1))
        if manifest.get("fingerprint") != fingerprint or manifest.get("global_step") != step:
            raise ValueError("拒绝轮换来源不一致的检查点")
        if not {"model/model.safetensors", "ref_model/model.safetensors", "training_state.pt"}.issubset(manifest["files"]):
            raise ValueError("检查点尚未完整提交")
        for relative, expected in manifest["files"].items():
            file = directory / relative
            if not file.resolve().is_relative_to(directory.resolve()) or not file.is_file() or file.stat().st_size != expected["bytes"]:
                raise ValueError("检查点文件缺失、越界或长度不符")
        checkpoints.append((step, directory, manifest))
    checkpoints.sort(key=lambda entry: entry[0])
    if not checkpoints or checkpoints[-1][1] != latest:
        raise ValueError("只能在最新完整检查点提交后轮换")
    removed = []
    for step, directory, manifest in checkpoints[:-keep_last]:
        # 删除前再次核实绝对路径；保留小型哈希清单用于追溯。
        if directory.parent.resolve() != root or directory.resolve() != root / directory.name:
            raise ValueError("检查点路径在轮换前发生变化")
        for entry in directory.rglob("*"):
            if entry.is_symlink() or entry.is_junction() or not entry.resolve().is_relative_to(directory):
                raise ValueError("拒绝轮换包含链接的检查点")
        write_json(root / "retired-checkpoint-manifests" / f"{directory.name}.json", manifest)
        shutil.rmtree(directory)
        removed.append(step)
    return removed


def train_loop(model, ref_model, tokenizer, dataset, trie, sid_to_item, optimizer,
               scheduler, config, fingerprint, output_dir, resume_state=None,
               stop_after_steps=None):
    if model is ref_model:
        raise ValueError("当前模型与参考模型必须是独立对象")
    if not len(dataset):
        raise ValueError("训练集不能为空")
    if stop_after_steps is not None and (isinstance(stop_after_steps, bool)
                                       or not isinstance(stop_after_steps, int) or stop_after_steps <= 0):
        raise ValueError("stop_after_steps 必须为正整数")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("拒绝覆盖已有运行目录；续训请指定新的输出目录")
    device = torch.device(config["device"])
    ref_model.requires_grad_(False)
    ref_model.eval()
    shuffle = torch.Generator().manual_seed(config["seed"])
    aux_weight=config.get('sft_aux_weight',0.0)
    target_paths=build_target_sid_paths(sid_to_item,tokenizer) if aux_weight>0 else None
    if resume_state is None:
        seed_execution(config["seed"])
        order = torch.randperm(len(dataset), generator=shuffle).tolist()
        cursor, epoch, global_step, history = 0, 1, 0, []
    else:
        loop = resume_state["loop_state"]
        order, cursor, epoch, global_step = loop["order"], loop["cursor"], loop["epoch"], loop["global_step"]
        if sorted(order) != list(range(len(dataset))) or not 0 <= cursor <= len(dataset):
            raise ValueError("检查点的数据顺序或游标不合法")
        shuffle.set_state(loop["shuffle_rng"])
        history = list(resume_state["history"])
        if len(history) != global_step:
            raise ValueError("检查点日志数量与更新步数不一致")
        restore_rng(resume_state["rng"], device)
    if global_step >= config["max_steps"]:
        raise ValueError("此配置的更新步数已经完成")
    target_step = min(config["max_steps"], stop_after_steps or config["max_steps"])
    if target_step <= global_step:
        raise ValueError("停止步数必须大于检查点的已完成步数")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "run.json", {
        "fingerprint": fingerprint, "torch": torch.__version__,
        "transformers": transformers.__version__, "device": str(device),
        "optimizer_precision": config.get('optimizer_precision','native'),
    })
    latest_checkpoint = None
    status = "running"
    with (output_dir / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for record in history:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        log.flush()
        try:
            while global_step < target_step:
                if cursor == len(order):
                    epoch += 1
                    order = torch.randperm(len(dataset), generator=shuffle).tolist()
                    cursor = 0
                indices = order[cursor:cursor + config["batch_size"]]
                samples = [dataset[index] for index in indices]
                batch = collate_rl_batch(samples, tokenizer.pad_token_id)
                learning_rate = optimizer.param_groups[0]["lr"]
                started = time.monotonic()
                metrics = train_rl_step(
                    model, ref_model, tokenizer, batch, trie, sid_to_item, optimizer,
                    device, config["num_generations"], config["beta"], config["max_grad_norm"],
                    sft_aux_weight=aux_weight,target_paths=target_paths,
                )
                if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in metrics.values()):
                    raise ValueError("训练日志出现非有限数值")
                scheduler.step()
                global_step += 1
                cursor += len(indices)
                sync_steps = config["reference_sync_steps"]
                synced = sync_steps is not None and global_step % sync_steps == 0
                if synced:
                    sync_reference(model, ref_model, config["reference_mix_alpha"])
                record = {
                    "step": global_step, "epoch": epoch,
                    "row_indices": [sample["row_index"] for sample in samples],
                    "batch_size": len(samples), "learning_rate": learning_rate,
                    "next_learning_rate": optimizer.param_groups[0]["lr"],
                    "reference_synced": synced, "step_seconds": time.monotonic() - started,
                    **metrics,
                }
                history.append(record)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                if global_step % config["save_every_steps"] == 0 or global_step == target_step:
                    latest_checkpoint = save_rl_checkpoint(
                        output_dir / f"checkpoint-step{global_step:06d}",
                        model, ref_model, tokenizer, optimizer, scheduler, config, fingerprint,
                        {"global_step": global_step, "epoch": epoch, "cursor": cursor,
                         "order": order, "shuffle_rng": shuffle.get_state()},
                        history, device,
                    )
                    prune_rl_checkpoints(output_dir, latest_checkpoint,
                                         config.get("keep_last_checkpoints"), fingerprint)
                write_json(output_dir / "status.json", {
                    "status": "running", "optimizer_steps": global_step,
                    "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
                })
            status = "completed" if global_step == config["max_steps"] else "stopped_early"
        finally:
            write_json(output_dir / "status.json", {
                "status": status if status != "running" else "failed",
                "optimizer_steps": global_step,
                "latest_checkpoint": str(latest_checkpoint) if latest_checkpoint else None,
            })
    return {"status": status, "optimizer_steps": global_step,
            "checkpoint": str(latest_checkpoint), "history": history}


def run_training(config, resume_from=None, stop_after_steps=None):
    config = validate_config(config)
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 CUDA")
    if Path(config["output_dir"]).exists():
        raise FileExistsError("输出目录已经存在，拒绝覆盖")
    plan = preflight(config, verify_weights=True)
    dtype = getattr(torch, config["dtype"])
    if resume_from is None:
        model = AutoModelForCausalLM.from_pretrained(
            Path(config["sft_checkpoint_dir"]) / "model", local_files_only=True,
            trust_remote_code=False, dtype=dtype,
        ).to(device)
        ref_model = copy.deepcopy(model).requires_grad_(False).eval()
        tokenizer = plan["tokenizer"]
        optimizer = build_rl_optimizer(model,config)
        scheduler = build_sft_scheduler(optimizer, config["max_steps"], config["warmup_steps"])
        state = None
    else:
        loaded = load_rl_checkpoint(resume_from, plan["fingerprint"], device, dtype)
        model, ref_model, tokenizer = loaded["model"], loaded["ref_model"], loaded["tokenizer"]
        optimizer, scheduler, state = loaded["optimizer"], loaded["scheduler"], loaded["state"]
        if tokenizer_sid_fingerprint(tokenizer, plan["sid_index"]) != plan["tokenizer_fingerprint"]:
            raise ValueError("检查点 tokenizer 与本轮 SID 映射不一致")
    trie, sid_to_item = build_sid_constraints(plan["sid_index"], tokenizer)
    dataset = RLRecDataset(plan["dataset"].records, plan["sid_index"], tokenizer, config["max_prompt_length"])
    return train_loop(model, ref_model, tokenizer, dataset, trie, sid_to_item,
                      optimizer, scheduler, config, plan["fingerprint"], config["output_dir"],
                      state, stop_after_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--report")
    parser.add_argument("--resume-from")
    parser.add_argument("--output-dir")
    parser.add_argument("--stop-after-steps", type=int)
    args = parser.parse_args()
    if args.report and Path(args.report).exists():
        raise FileExistsError("拒绝覆盖已有报告")
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = str(Path(args.output_dir).resolve())
    if args.preflight_only:
        if args.resume_from or args.stop_after_steps:
            parser.error("预检模式不能续训或执行训练步")
        result = preflight(config, args.verify_weights)["report"]
    else:
        result = run_training(config, args.resume_from, args.stop_after_steps)
        result = {key: value for key, value in result.items() if key != "history"}
    if args.report:
        report = Path(args.report)
        if report.exists():
            raise FileExistsError("拒绝覆盖已有报告")
        write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
