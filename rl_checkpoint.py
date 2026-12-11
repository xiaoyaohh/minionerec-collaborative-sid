# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""保存和恢复 RL 的两个模型、优化器、调度器及可重放的数据与随机状态。"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sft_scheduler import build_sft_scheduler
from rl_master_optimizer import FP32MasterAdamW,build_rl_optimizer
from safetensors.torch import save_file,load_file


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def capture_rng(device):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]),
                  int(numpy_state[3]), float(numpy_state[4])],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device).cpu() if torch.device(device).type == "cuda" else None,
        "device_type": torch.device(device).type,
    }


def restore_rng(state, device):
    if state["device_type"] != torch.device(device).type:
        raise ValueError("精确续训要求使用相同的设备类型")
    random.setstate(state["python"])
    kind, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def save_rl_checkpoint(path, model, ref_model, tokenizer, optimizer, scheduler,
                       config, fingerprint, loop_state, history, device):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"拒绝覆盖已有检查点：{path}")
    temporary.mkdir(parents=True, exist_ok=False)
    rng = capture_rng(device)
    try:
        model.save_pretrained(temporary / "model")
        ref_model.save_pretrained(temporary / "ref_model")
        tokenizer.save_pretrained(temporary / "tokenizer")
        policy=config.get('optimizer_precision','native')
        master_names=None
        if policy=='fp32_master':
            if not isinstance(optimizer,FP32MasterAdamW):raise ValueError('FP32主权重配置与优化器不一致')
            save_file(optimizer.master_weights_for_save(),temporary/'master_weights.safetensors')
            master_names=list(optimizer.parameter_names)
        elif isinstance(optimizer,FP32MasterAdamW):raise ValueError('拒绝将主权重优化器保存为native检查点')
        state = {
            "format_version": 1, "config": config, "fingerprint": fingerprint,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "loop_state": loop_state, "history": history, "rng": rng,
            "optimizer_precision":policy,"master_parameter_names":master_names,
        }
        torch.save(state, temporary / "training_state.pt")
        files = {
            file.relative_to(temporary).as_posix(): {
                "bytes": file.stat().st_size, "sha256": sha256_file(file),
            }
            for file in sorted(temporary.rglob("*")) if file.is_file()
        }
        write_json(temporary / "checkpoint.json", {
            "format_version": 1, "fingerprint": fingerprint,
            "global_step": loop_state["global_step"], "files": files,
            "optimizer_precision":policy,
        })
        temporary.rename(path)
    finally:
        restore_rng(rng, device)
    return path


def load_rl_checkpoint(path, expected_fingerprint, device, dtype):
    path = Path(path)
    manifest = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest["fingerprint"] != expected_fingerprint:
        raise ValueError("续训检查点的配置、数据或源码指纹不一致")
    for relative, expected in manifest["files"].items():
        file = (path / relative).resolve()
        if not file.is_relative_to(path.resolve()):
            raise ValueError("检查点清单包含越界路径")
        if file.stat().st_size != expected["bytes"] or sha256_file(file) != expected["sha256"]:
            raise ValueError(f"检查点文件校验失败：{relative}")
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)
    if state["fingerprint"] != expected_fingerprint:
        raise ValueError("检查点状态与清单指纹不一致")
    if state["rng"]["device_type"] != torch.device(device).type:
        raise ValueError("续训设备类型与保存时不一致")
    config=state['config'];policy=config.get('optimizer_precision','native')
    if state.get('optimizer_precision','native')!=policy or manifest.get('optimizer_precision','native')!=policy:
        raise ValueError('检查点更新精度标记不一致')
    if policy=='fp32_master' and ('master_weights.safetensors' not in manifest['files'] or dtype!=torch.bfloat16):
        raise ValueError('主权重缺失或计算模型精度发生变化')
    model = AutoModelForCausalLM.from_pretrained(
        path / "model", local_files_only=True, trust_remote_code=False, dtype=dtype,
    ).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(
        path / "ref_model", local_files_only=True, trust_remote_code=False, dtype=dtype,
    ).to(device)
    ref_model.requires_grad_(False)
    ref_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True,
                                              trust_remote_code=False)
    optimizer=build_rl_optimizer(model,config)
    if policy=='fp32_master':
        master_weights=load_file(path/'master_weights.safetensors',device='cpu')
        optimizer.load_master_weights(master_weights,state['master_parameter_names'])
        del master_weights
    scheduler = build_sft_scheduler(optimizer, config["max_steps"], config["warmup_steps"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return {
        "model": model, "ref_model": ref_model, "tokenizer": tokenizer,
        "optimizer": optimizer, "scheduler": scheduler, "state": state,
    }
