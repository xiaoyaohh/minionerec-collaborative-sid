# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""将一批历史 prompt 生成为按输入分组的商品推荐列表。"""

import torch
from transformers import LogitsProcessorList

from sid_constraints import SIDLogitsProcessor


def generate_recommendations(
    model,
    tokenizer,
    batch,
    trie,
    sid_to_item,
    device,
    num_beams=50,
    recommend_k=50,
):
    """每条输入历史返回 recommend_k 个商品。

    batch 的每一行是一条历史，只包含生成用的 input_ids、attention_mask。
    model 应已放在 device 上；本函数只移动输入张量。
    返回 list[list[dict]]：外层对应输入行，内层按分数降序保存
    {"item_id": str, "score": float}。候选全集由 trie 和 sid_to_item 决定。
    """
    if not isinstance(batch, dict):
        raise ValueError("batch必须是包含输入张量的字典")
    if "labels" in batch:
        raise ValueError("生成时不应该有labels")
    if "input_ids" not in batch or "attention_mask" not in batch:
        raise ValueError("batch缺少input_ids或attention_mask")

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids必须是二维张量")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError("attention_mask必须是二维张量")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids和attention_mask形状不同")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids必须保存整数token ID")

    # 一行就是一条历史；列数是本批左侧补齐后的prompt长度。
    batch_size = input_ids.shape[0]
    prompt_length = input_ids.shape[1]
    if batch_size == 0 or prompt_length == 0:
        raise ValueError("生成批次和prompt不能为空")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask只能包含0和1")
    if not torch.all(attention_mask[:, -1] == 1) or torch.any(
        attention_mask[:, :-1] > attention_mask[:, 1:]
    ):
        raise ValueError("每条prompt必须非空，并采用左侧补齐")

    if not isinstance(sid_to_item, dict) or not sid_to_item:
        raise ValueError("SID反查表不能为空")
    if not isinstance(num_beams, int) or not isinstance(recommend_k, int):
        raise ValueError("束宽和推荐数量必须是整数")
    if not (
        2 <= num_beams <= len(sid_to_item)
        and 1 <= recommend_k <= num_beams
    ):
        raise ValueError("需满足2 <= 束宽 <= 商品总数，1 <= 推荐数量 <= 束宽")
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("tokenizer必须具有EOS ID和pad ID")

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    processor = SIDLogitsProcessor(trie, prompt_length)
    logits_processor = LogitsProcessorList([processor])

    model.eval()
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_processor=logits_processor,
            num_beams=num_beams,
            num_return_sequences=num_beams,
            do_sample=False,
            max_new_tokens=6,
            length_penalty=0.0,
            renormalize_logits=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    expected_rows = batch_size * num_beams
    sequences = output.sequences
    if (
        not isinstance(sequences, torch.Tensor)
        or sequences.ndim != 2
        or sequences.shape != (expected_rows, prompt_length + 6)
    ):
        raise ValueError("生成结果应为每条历史返回束宽条候选，每条恰好生成6个token")
    sequence_scores = getattr(output, "sequences_scores", None)
    if (
        not isinstance(sequence_scores, torch.Tensor)
        or sequence_scores.shape != (expected_rows,)
        or not torch.isfinite(sequence_scores).all()
    ):
        raise ValueError("生成结果的候选分数缺失、数量不符或含非有限值")

    completions = sequences[:, prompt_length:].tolist()
    for candidate_index, path in enumerate(completions):
        if path[-1] != tokenizer.eos_token_id:
            raise ValueError(f"第{candidate_index}条候选未以EOS结束")
        try:
            following_tokens = trie.allowed_next(path)
        except ValueError as exc:
            raise ValueError(f"第{candidate_index}条候选不是合法SID完整路径") from exc
        if following_tokens:
            raise ValueError(f"第{candidate_index}条候选尚未走到路径终点")

    decoded = tokenizer.batch_decode(
        completions,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    scores = sequence_scores.tolist()
    if len(decoded) != expected_rows:
        raise ValueError("解码结果数量与生成候选数量不一致")

    recommended = []
    # 外层：逐条处理输入历史，给每条历史建立独立的结果列表。
    for history_index in range(batch_size):
        row_start = history_index * num_beams
        one_history = []
        seen_items = set()

        # generate已将当前历史的beam按分数降序排列。
        # 内层：只查看这一条历史对应的num_beams条候选。
        for beam_index in range(num_beams):
            candidate_index = row_start + beam_index
            sid = decoded[candidate_index].strip()
            if sid not in sid_to_item:
                raise ValueError(f"第{candidate_index}条候选SID无法反查商品：{sid}")
            item_id = sid_to_item[sid]
            if not isinstance(item_id, str):
                raise ValueError("反查表中的商品ID必须为字符串")
            if item_id in seen_items:
                continue
            seen_items.add(item_id)
            one_history.append({
                "item_id": item_id,
                "score": float(scores[candidate_index]),
            })

        if len(one_history) < recommend_k:
            raise ValueError(
                f"第{history_index}条历史去重后只有{len(one_history)}个商品，"
                f"不足{recommend_k}个"
            )
        recommended.append(one_history[:recommend_k])

    return recommended
