# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""RL 推荐记录与批次；复用已验收的 prompt 编码和左侧补齐。"""

import ast
import csv
import hashlib
import json
import random

from torch.utils.data import Dataset

from sft_data import build_sid_rec_example, collate_sft_batch, encode_sft_example


def read_rl_records(train_file, sid_index):
    records = []
    with open(train_file, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"history_item_id", "item_id"}.issubset(reader.fieldnames or []):
            raise ValueError("训练文件缺少历史商品 ID 或目标商品 ID")
        for row_index, row in enumerate(reader):
            history = ast.literal_eval(row["history_item_id"])
            if not isinstance(history, (list, tuple)) or not history:
                raise ValueError(f"第 {row_index} 条记录的历史必须为非空列表")
            history = [str(item) for item in history]
            target = str(row["item_id"]).strip()
            if target not in sid_index or any(item not in sid_index for item in history):
                raise ValueError(f"第 {row_index} 条记录含本轮 SID 目录之外的商品")
            records.append({
                "row_index": row_index,
                "history_item_id": history,
                "item_id": target,
            })
    if not records:
        raise ValueError("训练文件不能为空")
    return records


def select_rl_records(records, max_examples, seed):
    if max_examples is None:
        return list(records)
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples <= 0:
        raise ValueError("max_train_examples 必须为正整数或 null")
    indices = sorted(random.Random(seed).sample(range(len(records)), min(max_examples, len(records))))
    return [records[index] for index in indices]


def records_fingerprint(records):
    payload = json.dumps(records, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RLRecDataset(Dataset):
    def __init__(self, records, sid_index, tokenizer, max_prompt_length=512):
        self.records = records
        self.sid_index = sid_index
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        example = build_sid_rec_example(row, self.sid_index)
        encoded = encode_sft_example(
            self.tokenizer, example["prompt"], response=None,
            max_length=self.max_prompt_length, training=False,
        )
        return {**encoded, "target_item_id": row["item_id"], "row_index": row["row_index"]}


def collate_rl_batch(samples, pad_token_id):
    if not samples:
        raise ValueError("RL 批次不能为空")
    if any("labels" in sample for sample in samples):
        raise ValueError("RL prompt 不能包含 SFT labels")
    targets = [sample["target_item_id"] for sample in samples]
    if any(not isinstance(target, str) or not target for target in targets):
        raise ValueError("RL 目标商品必须是非空字符串")
    prompts = [{"input_ids": sample["input_ids"], "attention_mask": sample["attention_mask"]}
               for sample in samples]
    batch = collate_sft_batch(prompts, pad_token_id)
    batch["target_item_ids"] = targets
    return batch
