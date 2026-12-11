import torch
import json
from pathlib import Path

from rqvae_model import RQVAE
from time import perf_counter

from torch.utils.data import DataLoader
from train_rqvae import train_one_epoch
import hashlib
import numpy as np
from rqvae_data import RQVAEDataset
from train_rqvae import build_shuffled_teacher


def save_rqvae_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    epoch,
    model_config,
    train_config,
    history,
    shuffle_generator,
):
    checkpoint_path = Path(checkpoint_path)
    parent_path = checkpoint_path.parent
    parent_path.mkdir(parents=True,exist_ok=True)
    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".tmp"
    )
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "model_config": model_config,
        "train_config": train_config,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "loader_rng_state": shuffle_generator.get_state(),
    }
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)

def load_rqvae_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path,weights_only=True,map_location="cpu")
    model = RQVAE(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=checkpoint["train_config"]["learning_rate"],
        weight_decay=checkpoint["train_config"]["weight_decay"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    shuffle_generator = torch.Generator()
    shuffle_generator.set_state(checkpoint["loader_rng_state"])
    model.train()
    torch.set_rng_state(checkpoint["torch_rng_state"])
    return {
        "model": model,
        "optimizer": optimizer,
        "shuffle_generator": shuffle_generator,
        "epoch": checkpoint["epoch"],
        "model_config": checkpoint["model_config"],
        "train_config": checkpoint["train_config"],
        "history": checkpoint["history"],
    }

def run_condition(
    output_dir,
    dataset,
    teacher_table,
    support_table,
    train_config,
    resume=False,
):
    output_dir = Path(output_dir)
    last_path = output_dir / "last.pt"
    if not resume:
        output_dir.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(train_config["seed"])
        initial = torch.load(
            train_config["initial_checkpoint"],
            map_location="cpu",
            weights_only=True,
        )
        model_config = initial["model_config"]
        model = RQVAE(**model_config)
        model.load_state_dict(initial["model_state"])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"],
        )
        shuffle_generator = torch.Generator().manual_seed(train_config["seed"])
        history = []
        start_epoch = 1
        save_rqvae_checkpoint(
            checkpoint_path=last_path,
            model=model,
            optimizer=optimizer,
            epoch=0,
            model_config=model_config,
            train_config=train_config,
            history=history,
            shuffle_generator=shuffle_generator,
        )
    else:
        loaded = load_rqvae_checkpoint(last_path)
        if loaded["train_config"] != train_config:
            raise ValueError("加载配置与传入配置不同，请检查")
        model_config = loaded["model_config"]
        model = loaded["model"]
        optimizer = loaded["optimizer"]
        shuffle_generator = loaded["shuffle_generator"]
        history = loaded["history"]
        start_epoch = loaded["epoch"] + 1
    loader = DataLoader(
        dataset,
        batch_size=train_config["batch_size"],
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        drop_last=False,
    )
    for epoch in range(start_epoch, train_config["epochs"] + 1):
        start_time = perf_counter()
        result = train_one_epoch(
            model,
            loader,
            optimizer,
            teacher_table,
            support_table,
            epoch,
            seed=train_config["seed"],
            n_groups=train_config["n_groups"],
            diversity_weight=train_config["diversity_weight"],
            collaborative_weight=train_config["collaborative_weight"],
        )
        seconds = perf_counter() - start_time
        record = result.copy()
        record["epoch"] = epoch
        record["seconds"] = seconds
        history.append(record)
        save_rqvae_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            model_config,
            train_config,
            history,
            shuffle_generator,
        )
        print(
            "条件：", train_config["arm"],
            "轮次：", epoch,
            "总损失：", result["loss"],
            flush=True,
        )
    history_path = output_dir / "history.json"
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return history

def main(seed=42, experiment_dir=None, data_dir=None, teacher_dir=None, initial_path=None, epochs=300):
    """Run three controlled SID-encoder conditions on the local CPU."""
    torch.set_num_threads(4)
    project_dir = Path(__file__).resolve().parent
    data_dir = Path(data_dir or "data/industrial")
    teacher_dir = Path(teacher_dir or "artifacts/teacher")
    initial_path = Path(initial_path or "artifacts/rqvae-init/initial_rqvae.pt")
    if experiment_dir is None:
        experiment_dir = project_dir / "runs" / f"rqvae-seed{seed}-run1"
    experiment_dir = Path(experiment_dir).resolve()

    # File fingerprints make changed inputs or training code visible on resume.
    asset_paths = {
        "content": data_dir / "Industrial_and_Scientific.emb-qwen-td.npy",
        "teacher": teacher_dir / "teacher_item_input.npy",
        "support": teacher_dir / "teacher_input_supported.npy",
        "initial": initial_path,
    }
    source_names = (
        "rqvae_model.py", "rqvae_data.py", "train_rqvae.py", "run_rqvae.py"
    )
    asset_hashes = {}
    for name, path in asset_paths.items():
        with path.open("rb") as file:
            asset_hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    source_hashes = {}
    for name in source_names:
        with (project_dir / name).open("rb") as file:
            source_hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()

    permutation_path = experiment_dir / "teacher_permutation.pt"
    common_config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "n_groups": 10,
        "diversity_weight": 1e-4,
        "num_threads": 4,
        "teacher_shuffle_seed": 2718,
        "initial_checkpoint": str(initial_path),
        "data_path": str(asset_paths["content"]),
        "teacher_dir": str(teacher_dir),
        "teacher_permutation": str(permutation_path),
        "asset_sha256": asset_hashes,
        "source_sha256": source_hashes,
    }

    # Reusing this directory resumes the same experiment, not a new recipe.
    experiment_dir.mkdir(parents=True, exist_ok=True)
    config_path = experiment_dir / "config.json"
    if config_path.is_file():
        recorded = json.loads(config_path.read_text(encoding="utf-8"))
        if recorded != common_config:
            raise ValueError("配置、输入或代码已变化，请使用新的实验目录")
    else:
        temporary_config = config_path.with_name(config_path.name + ".tmp")
        temporary_config.write_text(
            json.dumps(common_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_config.replace(config_path)

    # Preserve the exact training source alongside this experiment.
    source_dir = experiment_dir / "source"
    source_dir.mkdir(exist_ok=True)
    for name in source_names:
        source_bytes = (project_dir / name).read_bytes()
        destination = source_dir / name
        if destination.exists():
            if destination.read_bytes() != source_bytes:
                raise ValueError(f"代码快照不一致：{name}")
        else:
            destination.write_bytes(source_bytes)

    dataset = RQVAEDataset(np.load(asset_paths["content"], mmap_mode="r"))
    teacher_table = torch.tensor(
        np.load(asset_paths["teacher"]), dtype=torch.float32
    )
    support_table = torch.tensor(
        np.load(asset_paths["support"]), dtype=torch.bool
    )
    if teacher_table.shape[0] != len(dataset) or support_table.shape != (len(dataset),):
        raise ValueError("内容、教师表和支持掩码的商品数量不一致")

    # Build this fixed control once; never reshuffle it inside the epoch loop.
    control = build_shuffled_teacher(
        teacher_table, support_table, seed=common_config["teacher_shuffle_seed"]
    )
    mapping = {
        "supported_ids": control["supported_ids"],
        "source_ids": control["source_ids"],
    }
    if permutation_path.is_file():
        recorded = torch.load(permutation_path, map_location="cpu", weights_only=True)
        if set(recorded) != set(mapping) or any(
            not torch.equal(recorded[name], mapping[name]) for name in mapping
        ):
            raise ValueError("打乱教师的置换与已有实验不一致")
    else:
        temporary_mapping = permutation_path.with_name(permutation_path.name + ".tmp")
        torch.save(mapping, temporary_mapping)
        temporary_mapping.replace(permutation_path)

    conditions = [
        ("content_div", 0.0, teacher_table),
        ("content_cf_div", 0.02, teacher_table),
        ("content_shuffled_cf_div", 0.02, control["teacher_table"]),
    ]
    print("本地CPU训练；种子：", seed, "每条件轮数：", common_config["epochs"], flush=True)
    print("实验目录：", experiment_dir, flush=True)

    for arm, weight, condition_teacher in conditions:
        train_config = dict(common_config)
        train_config["arm"] = arm
        train_config["collaborative_weight"] = weight
        output_dir = experiment_dir / arm
        resume = (output_dir / "last.pt").is_file()
        print("开始条件：", arm, "模式：", "恢复" if resume else "新建", flush=True)
        history = run_condition(
            output_dir=output_dir,
            dataset=dataset,
            teacher_table=condition_teacher,
            support_table=support_table,
            train_config=train_config,
            resume=resume,
        )
        print("条件完成：", arm, "已完成轮次：", history[-1]["epoch"], flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Three controlled RQ-VAE arms; requires prepared assets")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--teacher-dir", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if not args.train:
        parser.error("Training requires explicit --train")
    main(args.seed, args.output_dir, args.data_dir, args.teacher_dir, args.initial_checkpoint, args.epochs)
