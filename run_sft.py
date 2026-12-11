# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
import json
import pandas as pd
import hashlib
import math
import argparse
from pathlib import Path
from sft_model import prepare_sft_model
from sft_checkpoint import load_sft_checkpoint,save_sft_checkpoint
from sft_data import build_sft_examples,build_sid_rec_example,SFTDataset,collate_sft_batch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_sft import evaluate_sft_loss,train_sft_epoch
from torch.utils.data import DataLoader
from functools import partial
from sft_scheduler import build_sft_scheduler


def _validate_sft_training_sizes(num_epochs, micro_batch_size, grad_accum_steps):
    """在读取数据或计算训练步数前，检查三项计数参数。"""
    for name, value in (
        ("num_epochs", num_epochs),
        ("micro_batch_size", micro_batch_size),
        ("grad_accum_steps", grad_accum_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} 必须是正整数，当前值为 {value!r}")


def run_sft_training(
    train_file,
    valid_file,
    item_file,
    sid_index_file,
    base_model_dir,
    output_dir,
    train_config,
    num_epochs,
    resume_from=None,
    device="cpu",
):
    _validate_sft_training_sizes(
        num_epochs,
        train_config["micro_batch_size"],
        train_config["grad_accum_steps"],
    )
    train_config = train_config.copy()
    sid_index_file = Path(sid_index_file)
    output_dir = Path(output_dir)
    actual_hash = hashlib.sha256(
        sid_index_file.read_bytes()
    ).hexdigest()
    if actual_hash != train_config["sid_index_sha256"]:
        raise ValueError("SID文件与配置不对应")
    train_rows = pd.read_csv(train_file).to_dict('records')
    valid_rows = pd.read_csv(valid_file).to_dict('records')
    with open(item_file, "r", encoding="utf-8") as f:
        items = json.load(f)
    with open(sid_index_file, "r", encoding="utf-8") as f:
        sid_index = json.load(f)
    training_examples = build_sft_examples(train_rows, items, sid_index)

    micro_batches_per_epoch = math.ceil(
        len(training_examples) / train_config["micro_batch_size"]
    )
    updates_per_epoch = math.ceil(
        micro_batches_per_epoch / train_config["grad_accum_steps"]
    )
    total_steps = num_epochs * updates_per_epoch
    train_config["total_steps"] = total_steps

    
    if resume_from is None:
        output_dir.mkdir(parents=True, exist_ok=False)
        base_model_dir = Path(base_model_dir)
        torch.manual_seed(train_config["seed"])
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(train_config["seed"])
        model = AutoModelForCausalLM.from_pretrained(
            base_model_dir,
            local_files_only=True,
            dtype="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        prepare_sft_model(model,tokenizer,train_config["n_codes"])
        model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"],
        )
        scheduler = build_sft_scheduler(
            optimizer,
            train_config["total_steps"],
            train_config["warmup_steps"],
        )

        history = []
        total_optimizer_steps = 0
        completed_epoch = 0
        last_checkpoint_dir = None
        best_checkpoint_dir = None
        best_valid_loss = float("inf")

    else:
        result = load_sft_checkpoint(resume_from,expected_config=train_config,device=device)
        model = result["model"]
        tokenizer = result["tokenizer"]
        optimizer = result["optimizer"]
        scheduler = result["scheduler"]
        shuffle_generator = result["shuffle_generator"]
        history = result["history"]
        total_optimizer_steps = result["optimizer_steps"]
        completed_epoch = result["epoch"]
        last_checkpoint_dir = Path(resume_from)
        best_valid_loss = float("inf")
        for record in history:
            epoch = record["epoch"]
            loss = record["valid"]["loss"]
            if loss < best_valid_loss:
                best_valid_loss = loss
                best_checkpoint_dir = output_dir / f"checkpoint-epoch{epoch:03d}"

    valid_examples = []
    for row in valid_rows:
        valid_example = build_sid_rec_example(row, sid_index)
        valid_examples.append(valid_example)

    train_dataset = SFTDataset(training_examples,tokenizer,train_config["max_length"])
    valid_dataset = SFTDataset(valid_examples,tokenizer,train_config["max_length"])

    batch_collator = partial(
        collate_sft_batch,
        pad_token_id=tokenizer.eos_token_id,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["micro_batch_size"],
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        drop_last=False,
        collate_fn=batch_collator,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=train_config["micro_batch_size"],
        shuffle=False,
        generator=None,
        num_workers=0,
        drop_last=False,
        collate_fn=batch_collator,
    )

    for epoch in range(completed_epoch+1,num_epochs+1):
        current_checkpoint_dir = output_dir / f"checkpoint-epoch{epoch:03d}"
        train_states = train_sft_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            grad_accum_steps=train_config["grad_accum_steps"],
            max_grad_norm=train_config["max_grad_norm"],
            scheduler=scheduler,
        )
        valid_states = evaluate_sft_loss(model, valid_loader, device=device)
        total_optimizer_steps += train_states["optimizer_steps"]
        completed_epoch = epoch
        history.append({
            "epoch": epoch,
            "train": train_states,
            "valid": valid_states,
        })
        save_sft_checkpoint(
            checkpoint_dir=current_checkpoint_dir,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            epoch=epoch,
            optimizer_steps=total_optimizer_steps,
            train_config=train_config,
            history=history,
            shuffle_generator=shuffle_generator,
            scheduler=scheduler,
        )
        last_checkpoint_dir = current_checkpoint_dir
        if valid_states["loss"] < best_valid_loss:
            best_valid_loss = valid_states["loss"]
            best_checkpoint_dir = current_checkpoint_dir

    return {
        "epoch": completed_epoch,
        "optimizer_steps": total_optimizer_steps,
        "history": history,
        "last_checkpoint": str(last_checkpoint_dir),
        "best_checkpoint": str(best_checkpoint_dir),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        run_config = json.load(f)
    run_config["resume_from"] = args.resume_from
    if run_config["resume_from"] is None and run_config["base_model_dir"] is None:
        raise ValueError("新建项目，请先准备完整模型目录")
    result = run_sft_training(**run_config)
    print(result)

if __name__ == "__main__":
    main()
