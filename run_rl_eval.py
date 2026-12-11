# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""RL 检查点评测适配；复用已验证的 SFT 评测预检、生成与指标。"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate_rec import generate_recommendations
from rec_metrics import compute_ranking_metrics
from rl_checkpoint import sha256_file, write_json
from run_rec_eval import run_rec_evaluation
from sft_data import SFTDataset, build_sid_rec_example, collate_sft_batch
from sid_constraints import build_sid_constraints


BASELINE_PATHS = ("checkpoint_dir", "sft_config_file", "backup_manifest_file",
                  "sid_index_file", "eval_file", "output_dir")
ARCHITECTURE_KEYS = (
    "model_type", "architectures", "vocab_size", "hidden_size", "intermediate_size",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "max_position_embeddings", "tie_word_embeddings", "eos_token_id", "bos_token_id",
    "pad_token_id", "rope_theta", "rope_scaling", "rms_norm_eps", "hidden_act",
)


def preflight_rl_evaluation(config, verify_weights=False):
    """仅验证当前模型和 tokenizer；不读取参考模型、优化器或训练状态。"""
    config = dict(config)
    required = {"baseline_config", "checkpoint_dir", "output_dir",
                "expected_training_fingerprint", "expected_optimizer_steps"}
    if set(config) != required:
        raise ValueError("RL 评测配置字段缺失或包含未知字段")
    fingerprint = config["expected_training_fingerprint"]
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("必须提供训练预检得到的 SHA256 指纹")
    step = config["expected_optimizer_steps"]
    if type(step) is not int or step < 1:
        raise ValueError("expected_optimizer_steps 必须为正整数")
    checkpoint = Path(config["checkpoint_dir"]).resolve(strict=True)
    output = Path(config["output_dir"]).resolve()
    if output == checkpoint or output.is_relative_to(checkpoint):
        raise ValueError("评测输出不得写入检查点内")
    baseline = dict(config["baseline_config"])
    baseline["output_dir"] = str(output)
    # 此入口负责沿用原来的 SID、数据、词表、源码与确定性生成协议。
    baseline_plan = run_rec_evaluation(baseline, preflight_only=True)
    baseline = baseline_plan["run_config"]
    manifest = json.loads((checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    training = json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))
    run = json.loads((checkpoint.parent / "run.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("fingerprint") != fingerprint or run.get("fingerprint") != fingerprint:
        raise ValueError("RL 检查点与预先固定的训练指纹不一致")
    if manifest.get("global_step") != step or checkpoint.name != f"checkpoint-step{step:06d}":
        raise ValueError("RL 检查点更新步数与实验方案不一致")
    if training.get("condition") != baseline["condition"] or checkpoint.parent.name != baseline["condition"]:
        raise ValueError("RL 检查点所属条件不一致")
    if training.get("sid_index_sha256") != baseline_plan["sid_index_sha256"]:
        raise ValueError("RL 与 SFT 评测使用的 SID 不一致")
    inference = {}
    for relative, expected in manifest["files"].items():
        if not relative.startswith(("model/", "tokenizer/")):
            continue
        file = checkpoint / relative
        if not file.resolve().is_relative_to(checkpoint) or file.is_symlink() or not file.is_file():
            raise ValueError("推理文件缺失、为链接或超出检查点目录")
        if file.stat().st_size != expected["bytes"]:
            raise ValueError(f"推理文件大小不符：{relative}")
        is_weight = relative == "model/model.safetensors"
        if (verify_weights or not is_weight) and sha256_file(file) != expected["sha256"]:
            raise ValueError(f"推理文件 SHA256 不符：{relative}")
        if relative.startswith("tokenizer/"):
            initial = Path(baseline["checkpoint_dir"]) / relative
            if sha256_file(initial) != expected["sha256"]:
                raise ValueError("RL tokenizer 与该条件的 SFT tokenizer 不一致")
        inference[relative] = expected
    necessary = {"model/config.json", "model/generation_config.json", "model/model.safetensors",
                 "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"}
    if not necessary.issubset(inference):
        raise ValueError("RL 检查点缺少必要的推理文件")
    actual = {file.relative_to(checkpoint).as_posix()
              for name in ("model", "tokenizer") for file in (checkpoint / name).rglob("*") if file.is_file()}
    if actual != set(inference):
        raise ValueError("推理目录包含未列入清单的文件")
    current_config = json.loads((checkpoint / "model/config.json").read_text(encoding="utf-8"))
    initial_config = json.loads((Path(baseline["checkpoint_dir"]) / "model/config.json").read_text(encoding="utf-8"))
    if any(current_config.get(key) != initial_config.get(key) for key in ARCHITECTURE_KEYS):
        raise ValueError("RL 模型结构与初始 SFT 模型不一致")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint / "tokenizer", local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    sid_index = json.loads(Path(baseline["sid_index_file"]).read_text(encoding="utf-8"))
    trie, sid_to_item = build_sid_constraints(sid_index, tokenizer)
    with Path(baseline["eval_file"]).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if baseline["max_examples"] is not None:
        rows = rows[:baseline["max_examples"]]
    dataset = SFTDataset([{"prompt": build_sid_rec_example(row, sid_index)["prompt"]} for row in rows],
                         tokenizer, max_length=baseline["max_length"], training=False)
    plan = {
        "status": "preflight_passed", "model_loaded": False,
        "condition": baseline["condition"], "split": baseline["split"],
        "checkpoint_dir": str(checkpoint), "training_fingerprint": fingerprint,
        "optimizer_steps": step, "selected_records": len(rows),
        "inference_files": inference, "model_weights_sha256_verified": bool(verify_weights),
        "checkpoint_manifest_sha256": sha256_file(checkpoint / "checkpoint.json"),
        "baseline_provenance": baseline_plan, "protocol": baseline_plan["protocol"],
        "runner_sha256": sha256_file(__file__),
    }
    return {"plan": plan, "baseline": baseline, "checkpoint": checkpoint, "output": output,
            "tokenizer": tokenizer, "dataset": dataset, "rows": rows, "trie": trie, "sid_to_item": sid_to_item}


def run_rl_evaluation(config, preflight_only=False):
    started = time.monotonic()
    context = preflight_rl_evaluation(config, verify_weights=not preflight_only)
    plan = context["plan"]
    if preflight_only:
        return plan
    output, checkpoint, tokenizer = context["output"], context["checkpoint"], context["tokenizer"]
    baseline, rows = context["baseline"], context["rows"]
    if output.exists():
        raise FileExistsError("拒绝覆盖已有 RL 评测结果")
    device = torch.device(baseline["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("没有可用 CUDA；请先使用预检模式")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "plan.json", plan)
    processed, batches = 0, 0
    status = {"status": "running", "processed_records": 0, "total_records": len(rows),
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output / "status.json", status)
    try:
        torch.manual_seed(baseline["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(baseline["seed"])
        model = AutoModelForCausalLM.from_pretrained(checkpoint / "model", local_files_only=True,
                                                   trust_remote_code=False, dtype="auto").to(device)
        if model.get_input_embeddings().weight.shape[0] != len(tokenizer) or model.get_output_embeddings().weight.shape[0] != len(tokenizer):
            raise ValueError("模型实际词表行数与 tokenizer 不一致")
        loader = DataLoader(context["dataset"], batch_size=baseline["batch_size"], shuffle=False,
                            drop_last=False, num_workers=0,
                            collate_fn=partial(collate_sft_batch, pad_token_id=tokenizer.pad_token_id))
        all_recommendations = []
        partial_predictions = output / "predictions.jsonl.partial"
        with partial_predictions.open("x", encoding="utf-8") as stream:
            for batch in loader:
                recommendations = generate_recommendations(model, tokenizer, batch, context["trie"],
                    context["sid_to_item"], device, num_beams=baseline["num_beams"], recommend_k=baseline["recommend_k"])
                if len(recommendations) != batch["input_ids"].shape[0]:
                    raise ValueError("生成结果数量与批次大小不一致")
                for offset, items in enumerate(recommendations):
                    index = processed + offset
                    stream.write(json.dumps({"row_index": index, "user_id": str(rows[index].get("user_id", "")),
                        "history_item_id": rows[index]["history_item_id"], "target_item_id": str(rows[index]["item_id"]),
                        "recommendations": items}, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                all_recommendations.extend(recommendations)
                processed += len(recommendations)
                batches += 1
                status.update(processed_records=processed, completed_batches=batches)
                write_json(output / "status.json", status)
                if batches == 1 or batches % 25 == 0 or processed == len(rows):
                    print(f"RL_EVAL_PROGRESS {baseline['condition']} {processed}/{len(rows)}", flush=True)
        if processed != len(rows):
            raise ValueError("评测记录数量不完整")
        result = {**plan, "status": "completed", "model_loaded": True,
                  "metrics": compute_ranking_metrics(all_recommendations, [str(row["item_id"]) for row in rows], ks=baseline["ks"]),
                  "completed_batches": batches, "elapsed_seconds": time.monotonic() - started}
        write_json(output / "metrics.json", result)
        partial_predictions.replace(output / "predictions.jsonl")
        status.update(status="completed", finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=result["elapsed_seconds"])
        write_json(output / "status.json", status)
        return result
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "status.json", status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()
    path = Path(args.config).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for mapping, keys in ((config, ("checkpoint_dir", "output_dir")), (config["baseline_config"], BASELINE_PATHS)):
        for key in keys:
            if key in mapping and not Path(mapping[key]).is_absolute():
                mapping[key] = str((path.parent / mapping[key]).resolve())
    report = Path(args.report).resolve() if args.report else None
    if report is not None and report.exists():
        raise FileExistsError("拒绝覆盖已有报告")
    result = run_rl_evaluation(config, preflight_only=args.preflight_only)
    if report is not None:
        write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
