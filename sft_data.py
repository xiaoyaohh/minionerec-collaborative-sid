# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""MiniOneRec 的 SFT 数据模块：原始记录 -> 文本样本 -> 编码 -> 批次。

输入结构：
    rows: CSV 记录列表。每条记录使用 history_item_id（例如 "[117]"）
          和 item_id（例如 "118"）；CSV 中旧的 SID 字段不参与构造。
    items: {"118": {"title": "商品标题", "description": ..., ...}}。
    sid_index: {"118": ["<a_29>", "<b_175>", "<c_97>", "<d_0>"]}。

文本样本为 {"task": str, "prompt": str, "response": str}。
response 保留原模板的末尾换行；编码时添加 EOS，单条样本不补齐。
本模块不加载语言模型，不启动训练。
"""

import ast

import torch
from torch.utils.data import Dataset

_INSTRUCTION_PREFIX = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request. \n\n### Instruction:\n"
)
SID_REC_INSTRUCTION = (
    _INSTRUCTION_PREFIX
    + "Can you predict the next possible item that the user may expect?\n\n"
)
ITEM_ALIGN_INSTRUCTION = (
    _INSTRUCTION_PREFIX
    + "Answer the question about item identification.\n\n"
)
FUSION_REC_INSTRUCTION = (
    _INSTRUCTION_PREFIX
    + "Can you recommend the next item for the user based on their interaction history?\n\n"
)


def format_sft_prompt(instruction, user_input):
    """把完整指令前缀与具体问题拼接为以回答边界结尾的提示字符串。"""
    return instruction + "### User Input: \n" + user_input + "\n\n### Response:\n"


def _item_sid(item_id, sid_index):
    """按字符串商品 ID 查询四段列表，返回拼接后的完整 SID。"""
    parts = sid_index[str(item_id)]
    if not isinstance(parts, (list, tuple)) or len(parts) != 4:
        raise ValueError(f"商品 {item_id} 的 SID 必须包含四段字符串")
    if not all(isinstance(part, str) for part in parts):
        raise ValueError(f"商品 {item_id} 的 SID 各段必须是字符串")
    return "".join(parts)


def _history_text(row, sid_index):
    """解析商品 ID 历史，按原顺序查询本次 SID，并用逗号和空格连接。"""
    history_ids = row["history_item_id"]
    if isinstance(history_ids, str):
        history_ids = ast.literal_eval(history_ids)
    if not isinstance(history_ids, (list, tuple)) or not history_ids:
        raise ValueError("交互记录必须包含非空的历史商品 ID 列表")
    return ", ".join(_item_sid(item_id, sid_index) for item_id in history_ids)


def _item_title(item_id, items):
    title = items[str(item_id)]["title"]
    if not isinstance(title, str):
        raise TypeError(f"商品 {item_id} 的 title 必须是字符串")
    return title


def build_sid_rec_example(row, sid_index):
    """一条交互 -> {prompt, response}；历史 SID 预测下一商品 SID。

    保持此函数原有的两个字段接口；不读取 CSV 的旧 SID，不修改输入。
    """
    history = _history_text(row, sid_index)
    target_sid = _item_sid(row["item_id"], sid_index)
    user_input = (
        f"The user has interacted with items {history} in chronological order. "
        "Can you predict the next possible item that the user may expect?"
    )
    return {
        "prompt": format_sft_prompt(SID_REC_INSTRUCTION, user_input),
        "response": target_sid + "\n",
    }


def build_fusion_rec_example(row, items, sid_index):
    """一条交互 -> {prompt, response}；历史 SID 预测下一商品标题。"""
    history = _history_text(row, sid_index)
    title = _item_title(row["item_id"], items)
    user_input = (
        f"The user has sequentially interacted with items {history}. "
        "Can you recommend the next item for him? Tell me the title of the item"
    )
    return {
        "prompt": format_sft_prompt(FUSION_REC_INSTRUCTION, user_input),
        "response": title + "\n",
    }


def build_sft_examples(rows, items, sid_index):
    """构造原项目三类 SFT 任务，返回包含四种 task 的文本样本列表。

    顺序与原 ConcatDataset 一致：sid_rec、sid2title、title2sid、fusion_rec。
    交互记录不去重。商品按数值 ID 递增遍历；同名标题的反向映射
    后写覆盖前写，沿用原源码规则。输入数据不会被修改。
    """
    sid_rec = []
    fusion_rec = []
    for row in rows:
        sid_rec.append({"task": "sid_rec", **build_sid_rec_example(row, sid_index)})
        fusion_rec.append({
            "task": "fusion_rec", **build_fusion_rec_example(row, items, sid_index),
        })

    sid2title = []
    title_to_sid = {}
    for item_id in sorted(items, key=int):
        title = _item_title(item_id, items)
        sid = _item_sid(item_id, sid_index)
        sid2title.append({
            "task": "sid2title",
            "prompt": format_sft_prompt(
                ITEM_ALIGN_INSTRUCTION, f'What is the title of item "{sid}"?',
            ),
            "response": title + "\n",
        })
        title_to_sid[title] = sid

    title2sid = []
    for title, sid in title_to_sid.items():
        title2sid.append({
            "task": "title2sid",
            "prompt": format_sft_prompt(
                ITEM_ALIGN_INSTRUCTION, f"Which item has the title: {title}?",
            ),
            "response": sid + "\n",
        })
    return sid_rec + sid2title + title2sid + fusion_rec


def encode_sft_example(
    tokenizer,
    prompt,
    response=None,
    max_length=512,
    training=True,
):
    if max_length <= 0:
        raise ValueError("max_length 必须大于 0")
    eos_id = tokenizer.eos_token_id
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if training:
        if  response is None:
            raise ValueError("无正确回答")
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        keep_len = max_length - len(response_ids) - 1 
        if keep_len < 1:
            raise ValueError("完整回答过长")
        if keep_len < len(prompt_ids):
            prompt_ids = prompt_ids[-keep_len:]
        input_ids = prompt_ids + response_ids +[eos_id]
        attention_mask = [1] * (len(prompt_ids)+len(response_ids)+1)
        labels = [-100] * len(prompt_ids) + response_ids + [eos_id]
        if not len(input_ids) == len(attention_mask) == len(labels):
            raise ValueError("三项长度不一致")
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    else:
        if response is not None:
            raise ValueError("已有正确回答")
        if len(prompt_ids) > max_length:
            prompt_ids = prompt_ids[-max_length:]
        input_ids = prompt_ids
        attention_mask = [1] * len(prompt_ids)
        if not len(input_ids) == len(attention_mask):
            raise ValueError("两项长度不一致")
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }


def collate_sft_batch(samples, pad_token_id):
    if not samples:
        raise ValueError("批次不能为空")
    n = sum("labels" in sample for sample in samples)
    if n != len(samples) and n !=0:
        raise ValueError("混合样本")
    if n == len(samples):
        max_len = max(len(sample["input_ids"]) for sample in samples)
        input_ids = []
        attention_mask = []
        labels = []
        for sample in samples:
            sample_input_ids = sample["input_ids"]
            sample_attention_mask = sample["attention_mask"]
            sample_labels = sample["labels"]
            if len(sample_input_ids) < max_len:
                pad_len = max_len - len(sample_input_ids)
                sample_input_ids = [pad_token_id] * pad_len + sample_input_ids
                sample_attention_mask = [0] * pad_len + sample_attention_mask
                sample_labels = [-100] * pad_len + sample_labels
            input_ids.append(sample_input_ids)
            attention_mask.append(sample_attention_mask)
            labels.append(sample_labels)
        input_ids = torch.tensor(input_ids,dtype=torch.long)
        attention_mask = torch.tensor(attention_mask,dtype=torch.long)
        labels = torch.tensor(labels,dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    if n == 0:
        max_len = max(len(sample["input_ids"]) for sample in samples)
        input_ids = []
        attention_mask = []
        for sample in samples:
            sample_input_ids = sample["input_ids"]
            sample_attention_mask = sample["attention_mask"]
            if len(sample_input_ids) < max_len:
                pad_len = max_len - len(sample_input_ids)
                sample_input_ids = [pad_token_id] * pad_len + sample_input_ids
                sample_attention_mask = [0] * pad_len + sample_attention_mask
            input_ids.append(sample_input_ids)
            attention_mask.append(sample_attention_mask)
        input_ids = torch.tensor(input_ids,dtype=torch.long)
        attention_mask = torch.tensor(attention_mask,dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

class SFTDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=512, training=True):
        super().__init__()
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.training = training
    def __len__(self):
        return len(self.examples)
    def __getitem__(self, index):
        samples = self.examples[index]
        prompt = samples["prompt"]
        if self.training:
            response = samples["response"]
            return encode_sft_example(
                self.tokenizer,
                prompt,
                response=response,
                max_length=self.max_length,
                training=True,
            )
        else:
            return encode_sft_example(
                self.tokenizer,
                prompt,
                response=None,
                max_length=self.max_length,
                training=False,
            )
