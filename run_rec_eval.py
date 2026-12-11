# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""本轮最终SID的约束生成评测入口；支持不加载模型的预检。"""

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

import sft_data
import sft_tokens
import sid_constraints
import generate_rec
import rec_metrics
from sft_data import SFTDataset, build_sid_rec_example, collate_sft_batch
from sft_tokens import build_sid_tokens
from sid_constraints import build_sid_constraints
from generate_rec import generate_recommendations
from rec_metrics import compute_ranking_metrics


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_rec_evaluation(run_config, preflight_only=False):
    """预检后评测一个条件、一个数据划分；不会读取优化器续训状态。

    preflight_only=True 只读取数据、tokenizer和小型元信息，不加载模型权重，
    也不创建正式输出目录。实际评测按CSV顺序处理全部选中记录，保留尾批。
    """
    started = time.monotonic()
    config = dict(run_config)
    path_keys = (
        "checkpoint_dir", "sft_config_file", "backup_manifest_file",
        "sid_index_file", "eval_file", "output_dir",
    )
    for name in path_keys:
        if not config.get(name):
            raise ValueError(f"配置缺少路径：{name}")
        config[name] = str(Path(config[name]).expanduser().resolve())
    condition = config.get("condition")
    if (
        not isinstance(condition, str) or not condition
        or "/" in condition or "\\" in condition or condition in (".", "..")
    ):
        raise ValueError("condition必须是单个非空条件名")
    split = config.get("split")
    if split not in ("valid", "test"):
        raise ValueError("只支持valid或test划分")
    if Path(config["eval_file"]).name != f"{split}.csv":
        raise ValueError("数据文件名与声明的valid/test划分不一致")

    defaults = {"batch_size": 4, "num_beams": 50, "recommend_k": 50, "max_length": 512}
    for name, default in defaults.items():
        config.setdefault(name, default)
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"{name}必须是正整数")
    config.setdefault("seed", 42)
    config.setdefault("device", "cpu")
    config.setdefault("max_examples", None)
    config.setdefault("ks", [1, 3, 5, 10, 20, 50])
    if type(config["seed"]) is not int:
        raise ValueError("seed必须是整数")
    ks = config["ks"]
    if (
        not isinstance(ks, (list, tuple)) or not ks
        or any(type(k) is not int or k <= 0 for k in ks)
        or len(set(ks)) != len(ks)
        or max(ks) > config["recommend_k"]
    ):
        raise ValueError("ks必须是互不重复的正整数，且不超过每条历史的返回数量")
    config["ks"] = sorted(ks)
    limit = config["max_examples"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("max_examples应为正整数或null")
    if split == "test" and limit is not None:
        raise ValueError("小规模调试请使用valid；test评测要求全量记录")

    checkpoint = Path(config["checkpoint_dir"])
    model_dir = checkpoint / "model"
    tokenizer_dir = checkpoint / "tokenizer"
    if checkpoint.parent.name != condition:
        raise ValueError("检查点所属条件与condition不一致")
    sft_config = json.loads(Path(config["sft_config_file"]).read_text(encoding="utf-8"))
    source_condition = str(sft_config["output_dir"]).replace("\\", "/").rstrip("/").split("/")[-1]
    if source_condition != condition:
        raise ValueError("SFT来源配置所属条件不一致")
    training = sft_config["train_config"]
    n_codes = training["n_codes"]
    if type(n_codes) is not int or n_codes <= 0:
        raise ValueError("SFT配置中的n_codes无效")

    manifest_path = Path(config["backup_manifest_file"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    relative_checkpoint = f"{condition}/{checkpoint.name}"
    artifacts = {
        f"configs/{condition}.json": Path(config["sft_config_file"]),
        f"{relative_checkpoint}/model/config.json": model_dir / "config.json",
        f"{relative_checkpoint}/model/generation_config.json": model_dir / "generation_config.json",
        f"{relative_checkpoint}/tokenizer/tokenizer.json": tokenizer_dir / "tokenizer.json",
        f"{relative_checkpoint}/tokenizer/tokenizer_config.json": tokenizer_dir / "tokenizer_config.json",
    }
    artifact_hashes = {}
    for relative, path in artifacts.items():
        expected = manifest[relative]
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"检查点或配置文件缺失、长度不符：{path}")
        actual_hash = _sha256(path)
        if actual_hash != expected["sha256"]:
            raise ValueError(f"检查点或配置文件哈希不符：{path}")
        artifact_hashes[relative] = actual_hash
    weights = model_dir / "model.safetensors"
    weights_record = manifest[f"{relative_checkpoint}/model/model.safetensors"]
    if not weights.is_file() or weights.stat().st_size != weights_record["bytes"]:
        raise ValueError("模型权重文件缺失或长度不符")

    provenance = json.loads((manifest_path.parent / "provenance/manifest.json").read_text(encoding="utf-8"))
    for module in (sft_data, sft_tokens):
        name = Path(module.__file__).name
        if _sha256(module.__file__) != provenance["files"][f"src/{name}"]["sha256"]:
            raise ValueError(f"{name}与本轮SFT来源快照不同")
    sid_hash = _sha256(config["sid_index_file"])
    if sid_hash != training["sid_index_sha256"]:
        raise ValueError("SID索引与本条件SFT训练时使用的索引不一致")
    data_hash = _sha256(config["eval_file"])
    if data_hash != config.get("eval_file_sha256"):
        raise ValueError("评测数据与配置记录的哈希不一致")

    sid_index = json.loads(Path(config["sid_index_file"]).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id != tokenizer.eos_token_id:
        raise ValueError("本轮tokenizer应使用EOS作为补齐token")
    reserved = build_sid_tokens(n_codes)
    reserved_start = len(tokenizer) - len(reserved)
    if tokenizer.convert_tokens_to_ids(reserved) != list(range(reserved_start, len(tokenizer))):
        raise ValueError("SID保留token的编号或顺序不正确")
    if set(reserved).intersection(tokenizer.all_special_tokens):
        raise ValueError("SID token应注册为普通token")
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline_ids) != 1:
        raise ValueError("当前评测要求换行编码为一个token")
    trie, sid_to_item = build_sid_constraints(sid_index, tokenizer)
    for parts in sid_index.values():
        sid = "".join(parts)
        if tokenizer.encode(sid + "\n", add_special_tokens=False) != tokenizer.encode(sid, add_special_tokens=False) + newline_ids:
            raise ValueError("SID回答的编码不符合四段SID加换行的约定")
    if not (2 <= config["num_beams"] <= len(sid_to_item) and config["recommend_k"] <= config["num_beams"]):
        raise ValueError("束宽、返回数量和候选全集大小不匹配")
    model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if model_config["vocab_size"] != len(tokenizer) or model_config["eos_token_id"] != tokenizer.eos_token_id:
        raise ValueError("模型配置与tokenizer词表或EOS不对应")
    context_limit = model_config.get("max_position_embeddings", model_config.get("n_positions"))
    if context_limit is not None and config["max_length"] + 6 > context_limit:
        raise ValueError("prompt长度加完整回答超过模型上下文长度")

    with Path(config["eval_file"]).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"history_item_id", "item_id"}.issubset(reader.fieldnames or []):
            raise ValueError("评测CSV缺少历史商品ID或目标商品ID")
        source_rows = list(reader)
    rows = source_rows if limit is None else source_rows[:limit]
    if not rows:
        raise ValueError("评测数据不能为空")
    examples = []
    targets = []
    for row in rows:
        example = build_sid_rec_example(row, sid_index)
        # 只保留prompt；正确答案单独保存，不放入生成数据集。
        examples.append({"prompt": example["prompt"]})
        targets.append(str(row["item_id"]))
    dataset = SFTDataset(examples, tokenizer, max_length=config["max_length"], training=False)
    preview_lengths = []
    for index in sorted({0, len(dataset) - 1}):
        encoded = dataset[index]
        if set(encoded) != {"input_ids", "attention_mask"} or not encoded["input_ids"]:
            raise ValueError("生成模式编码包含了监督字段或空输入")
        preview_lengths.append(len(encoded["input_ids"]))

    plan = {
        "status": "preflight_passed", "model_loaded": False,
        "condition": condition, "split": split, "run_config": config,
        "source_records": len(source_rows), "selected_records": len(rows),
        "num_batches": math.ceil(len(rows) / config["batch_size"]),
        "catalog_size": len(sid_to_item), "vocab_size": len(tokenizer),
        "catalog_item_ids_sha256": hashlib.sha256(json.dumps(sorted(sid_index), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "generation_sample_lengths": preview_lengths,
        "sid_index_sha256": sid_hash, "eval_file_sha256": data_hash,
        "checkpoint_artifact_sha256": artifact_hashes,
        "model_weights_sha256": weights_record["sha256"],
        "model_weights_sha256_verified": False,
        "source_sha256": {Path(module.__file__).name: _sha256(module.__file__) for module in (sft_data, sft_tokens, sid_constraints, generate_rec, rec_metrics)},
        "runner_sha256": _sha256(__file__),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
        "protocol": {
            "max_new_tokens": 6, "length_penalty": 0.0,
            "do_sample": False, "renormalize_logits": False,
            "candidate_scope": "full_final_sid_catalog_including_history_items",
            "deduplication": "stable_per_history", "invalid_output": "raise",
            "record_order": "csv_order", "drop_last": False,
            "metric_denominator": "all_selected_records",
        },
    }
    if preflight_only:
        return plan

    output_dir = Path(config["output_dir"])
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前环境没有可用CUDA设备；可以先使用--preflight-only")
    # 正式加载前流式校验权重，不读取training_state.pt。
    if _sha256(weights) != weights_record["sha256"]:
        raise ValueError("模型权重SHA256与本轮备份清单不一致")
    plan["model_weights_sha256_verified"] = True
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "plan.json", plan)
    processed = 0
    completed_batches = 0
    status = {"status": "running", "condition": condition, "processed_records": 0, "total_records": len(rows), "started_at_utc": datetime.now(timezone.utc).isoformat()}
    _write_json(output_dir / "status.json", status)
    try:
        torch.manual_seed(config["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config["seed"])
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, dtype="auto")
        if model.get_input_embeddings().weight.shape[0] != len(tokenizer) or model.get_output_embeddings().weight.shape[0] != len(tokenizer):
            raise ValueError("模型实际输入或输出词表行数与tokenizer不对应")
        model.to(device)
        loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False, num_workers=0, collate_fn=partial(collate_sft_batch, pad_token_id=tokenizer.pad_token_id))
        all_recommendations = []
        partial_predictions = output_dir / "predictions.jsonl.partial"
        with partial_predictions.open("x", encoding="utf-8") as stream:
            for batch in loader:
                batch_recommendations = generate_recommendations(model, tokenizer, batch, trie, sid_to_item, device, num_beams=config["num_beams"], recommend_k=config["recommend_k"])
                if len(batch_recommendations) != batch["input_ids"].shape[0]:
                    raise ValueError("生成结果与当前批次的历史条数不同")
                for offset, recommendations in enumerate(batch_recommendations):
                    row_index = processed + offset
                    record = {"row_index": row_index, "user_id": str(rows[row_index].get("user_id", "")), "history_item_id": rows[row_index]["history_item_id"], "target_item_id": targets[row_index], "recommendations": recommendations}
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                all_recommendations.extend(batch_recommendations)
                processed += len(batch_recommendations)
                completed_batches += 1
                status.update(processed_records=processed, completed_batches=completed_batches)
                _write_json(output_dir / "status.json", status)
                if completed_batches == 1 or completed_batches % 25 == 0 or processed == len(rows):
                    print(f"EVAL_PROGRESS {condition} {processed}/{len(rows)}", flush=True)
        if processed != len(rows):
            raise ValueError("评测未覆盖全部选中记录")
        metrics = compute_ranking_metrics(all_recommendations, targets, ks=config["ks"])
        result = {**plan, "status": "completed", "model_loaded": True, "metrics": metrics, "completed_batches": completed_batches, "elapsed_seconds": time.monotonic() - started}
        _write_json(output_dir / "metrics.json", result)
        partial_predictions.replace(output_dir / "predictions.jsonl")
        status.update(status="completed", processed_records=processed, completed_batches=completed_batches, elapsed_seconds=result["elapsed_seconds"], finished_at_utc=datetime.now(timezone.utc).isoformat())
        _write_json(output_dir / "status.json", status)
        return result
    except BaseException as exc:
        status.update(status="failed", processed_records=processed, completed_batches=completed_batches, error_type=type(exc).__name__, error=str(exc), elapsed_seconds=time.monotonic() - started)
        _write_json(output_dir / "status.json", status)
        raise


def main():
    parser = argparse.ArgumentParser(description="约束生成推荐评测")
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight-only", action="store_true", help="只预检数据与tokenizer，不加载模型")
    parser.add_argument("--report", default=None, help="另存结果JSON；已有文件不会覆盖")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("checkpoint_dir", "sft_config_file", "backup_manifest_file", "sid_index_file", "eval_file", "output_dir"):
        if key in config and not Path(config[key]).is_absolute():
            config[key] = str((config_path.parent / config[key]).resolve())
    report = Path(args.report).expanduser().resolve() if args.report else None
    if report is not None and report.exists():
        raise FileExistsError(f"报告文件已存在：{report}")
    result = run_rec_evaluation(config, preflight_only=args.preflight_only)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        _write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
