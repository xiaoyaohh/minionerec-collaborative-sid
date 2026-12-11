# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""Export final, verified item SIDs from completed RQ-VAE checkpoints.

This is an inference/export utility. It never trains a model or changes a
checkpoint. The collision conversion is the learner's build_sid_index().
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from export_sid import build_sid_index
from rqvae_model import RQVAE


ARMS = ("content_div", "content_cf_div", "content_shuffled_cf_div")
INDEX_NAME = "Industrial_and_Scientific.index.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


@torch.no_grad()
def infer_indices(model, features, batch_size):
    model.eval()
    parts = []
    for start in range(0, len(features), batch_size):
        # Copy the memory-mapped slice; rows stay in numeric item-ID order.
        batch = torch.from_numpy(np.array(
            features[start:start + batch_size], dtype=np.float32, copy=True,
        ))
        if not torch.isfinite(batch).all().item():
            raise ValueError("Non-finite content features.")
        result = model(batch, use_sinkhorn=False)
        parts.append(result["indices"].cpu())
    return torch.cat(parts, dim=0)


def audit_mapping(indices, sid_index, n_codes):
    n_items = len(indices)
    if tuple(indices.shape) != (3686, 3):
        raise ValueError(f"Unexpected exported index shape: {tuple(indices.shape)}")
    if indices.min().item() < 0 or indices.max().item() >= n_codes:
        raise ValueError("A learned code index is outside the codebook.")
    if set(sid_index) != {str(item_id) for item_id in range(n_items)}:
        raise ValueError("SID mapping does not exactly cover the item catalog.")

    triples = [tuple(row) for row in indices.tolist()]
    groups = Counter(triples)
    if max(groups.values()) > n_codes:
        raise ValueError("A collision group exceeds the disambiguation capacity.")
    seen_counts = Counter()
    for item_id, triple in enumerate(triples):
        tokens = sid_index[str(item_id)]
        expected_prefix = [
            f"<{letter}_{code}>" for letter, code in zip("abc", triple)
        ]
        if not isinstance(tokens, list) or len(tokens) != 4:
            raise ValueError(f"Item {item_id} does not have four SID strings.")
        if tokens[:3] != expected_prefix:
            raise ValueError(f"Learned code prefix changed for item {item_id}.")
        if tokens[3] != f"<d_{seen_counts[triple]}>":
            raise ValueError(f"Unstable collision ordering for item {item_id}.")
        seen_counts[triple] += 1

    unique_full_sids = len({tuple(tokens) for tokens in sid_index.values()})
    if unique_full_sids != n_items:
        raise ValueError("Full item SIDs are not unique.")
    return {
        "n_items": n_items,
        "indices_shape": list(indices.shape),
        "unique_three_token_prefixes": len(groups),
        "collision_groups": sum(size > 1 for size in groups.values()),
        "items_in_collision_groups": sum(size for size in groups.values() if size > 1),
        "extra_items_sharing_prefix": n_items - len(groups),
        "max_collision_group_size": max(groups.values()),
        "used_codes_per_level": [indices[:, level].unique().numel() for level in range(3)],
        "max_disambiguation_index": max(groups.values()) - 1,
        "unique_full_sids": unique_full_sids,
        "full_coverage": True,
        "prefixes_preserved": True,
        "numeric_item_order_verified": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=(
        Path(__file__).resolve().parent / "runs" / "rqvae-seed42-run1"
    ))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    torch.set_num_threads(4)
    project_dir = Path(__file__).resolve().parent
    experiment_dir = args.experiment_dir.resolve()
    output_dir = experiment_dir / "sid-export-epoch300"
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing export: {output_dir}")

    config_path = experiment_dir / "config.json"
    config = read_json(config_path)
    if config["epochs"] != 300:
        raise ValueError("This exporter expects the agreed 300-epoch experiment.")
    for name, expected in config["source_sha256"].items():
        if sha256(project_dir / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    feature_path = Path(config["data_path"])
    feature_hash = sha256(feature_path)
    if feature_hash != config["asset_sha256"]["content"]:
        raise ValueError("Content features differ from the training artifact.")
    features = np.load(feature_path, mmap_mode="r")
    if tuple(features.shape) != (3686, 2560):
        raise ValueError(f"Unexpected feature shape: {features.shape}")
    research_dir = feature_path.parent.parent.parent
    item_path = research_dir / "mini-asset-audit-20261120" / "items.json"
    items = read_json(item_path)
    if set(items) != {str(item_id) for item_id in range(len(features))}:
        raise ValueError("Metadata IDs do not exactly match content feature rows.")

    # All arms must pass before any export directory or output file is created.
    prepared = []
    for arm in ARMS:
        arm_dir = experiment_dir / arm
        history_path = arm_dir / "history.json"
        history = read_json(history_path)
        if [row["epoch"] for row in history] != list(range(1, 301)):
            raise ValueError(f"Training history is not complete: {arm}")
        checkpoint_path = arm_dir / "last.pt"
        checkpoint_hash = sha256(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != 300 or checkpoint["history"] != history:
            raise ValueError(f"Checkpoint/history mismatch: {arm}")
        model = RQVAE(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        indices = infer_indices(model, features, args.batch_size)
        sid_index = build_sid_index(indices, n_codes=model.n_codes)
        audit = audit_mapping(indices, sid_index, model.n_codes)
        audit.update({
            "arm": arm,
            "epoch": checkpoint["epoch"],
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "history_sha256": sha256(history_path),
            "model_config": checkpoint["model_config"],
        })
        prepared.append((arm, indices, sid_index, audit))
        print(json.dumps(audit, ensure_ascii=False), flush=True)
        del model, checkpoint

    output_dir.mkdir(exist_ok=False)
    manifest = {
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(experiment_dir),
        "config_sha256": sha256(config_path),
        "features_path": str(feature_path),
        "features_sha256": feature_hash,
        "metadata_path": str(item_path),
        "metadata_sha256": sha256(item_path),
        "export_runner_sha256": sha256(Path(__file__)),
        "sid_converter_sha256": sha256(project_dir / "export_sid.py"),
        "frozen_source_sha256": config["source_sha256"],
        "assignment": "nearest-neighbor at all three learned levels",
        "use_sinkhorn": False,
        "item_order": "ascending numeric item ID; feature row i is item i",
        "disambiguation": "zero-based occurrence within each identical learned triple",
        "batch_size": args.batch_size,
        "num_threads": 4,
        "torch_version": torch.__version__,
        "reserved_tokens_per_group": 256,
        "reserved_token_groups": list("abcd"),
        "total_reserved_sid_tokens": 1024,
        "arms": {},
    }
    for arm, indices, sid_index, audit in prepared:
        arm_output = output_dir / arm
        arm_output.mkdir(exist_ok=False)
        index_path = arm_output / INDEX_NAME
        raw_path = arm_output / "indices.pt"
        write_json(index_path, sid_index)
        with raw_path.open("xb") as stream:
            torch.save(indices, stream)
        # Verify the persisted representation before publishing the manifest.
        if read_json(index_path) != sid_index:
            raise ValueError(f"Saved SID mapping differs: {arm}")
        if not torch.equal(torch.load(raw_path, weights_only=True), indices):
            raise ValueError(f"Saved raw indices differ: {arm}")
        audit.update({
            "index_file": str(index_path),
            "index_sha256": sha256(index_path),
            "raw_indices_sha256": sha256(raw_path),
        })
        write_json(arm_output / "audit.json", audit)
        manifest["arms"][arm] = audit
    write_json(output_dir / "manifest.json", manifest)
    print(f"PASS: all three final SID mappings exported and verified: {output_dir}")


if __name__ == "__main__":
    main()
