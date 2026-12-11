# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""生成按历史分组的 RL 候选，并检查生成数据的输入与输出约定。"""

import torch
from transformers import LogitsProcessorList

from sid_constraints import SIDLogitsProcessor


def generate_rl_candidates(
        model,
        tokenizer,
        batch,
        trie,
        sid_to_item,
        device,
        num_generations
):
    """返回 prompt、完整六 token 候选、掩码、商品 ID 和序列分数。

    batch 每行是一条仅含历史的 prompt，使用左侧补齐。候选 token 的
    返回形状为 [B, G, 6]，商品与分数按同一顺序组织为 [B, G]。
    """
    if not isinstance(batch, dict):
        raise ValueError("batch 必须是包含输入张量的字典")
    if "labels" in batch:
        raise ValueError("生成输入不能包含 labels")
    if "input_ids" not in batch or "attention_mask" not in batch:
        raise ValueError("batch 缺少 input_ids 或 attention_mask")

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids 必须是二维张量")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError("attention_mask 必须是二维张量")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids 与 attention_mask 的形状必须一致")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids 必须保存整数 token ID")

    B, P = input_ids.shape
    if B == 0 or P == 0:
        raise ValueError("历史批次和 prompt 不能为空")
    if torch.any(input_ids < 0):
        raise ValueError("input_ids 不能包含负数 token ID")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask 只能包含 0 和 1")
    if not torch.all(attention_mask[:, -1] == 1) or torch.any(
        attention_mask[:, :-1] > attention_mask[:, 1:]
    ):
        raise ValueError("每条 prompt 必须非空，并使用左侧补齐")

    if not isinstance(sid_to_item, dict) or not sid_to_item:
        raise ValueError("SID 反查表必须是非空字典")
    if not isinstance(num_generations, int) or not (
        2 <= num_generations <= len(sid_to_item)
    ):
        raise ValueError("候选数必须是整数，且满足 2 <= G <= 商品总数")
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("tokenizer 必须具有 EOS ID 和 pad ID")

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    processor = SIDLogitsProcessor(trie, P)
    logits_processor = LogitsProcessorList([processor])

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_processor=logits_processor,
                num_beams=num_generations,
                num_return_sequences=num_generations,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                max_new_tokens=6,
                length_penalty=0.0,
                renormalize_logits=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
    finally:
        model.train(was_training)

    expected_rows = B * num_generations
    sequences = getattr(output, "sequences", None)
    if (
        not isinstance(sequences, torch.Tensor)
        or sequences.ndim != 2
        or sequences.shape != (expected_rows, P + 6)
    ):
        raise ValueError("生成序列形状必须为 [B*G, P+6]")
    if sequences.dtype not in (torch.int32, torch.int64):
        raise ValueError("生成序列必须保存整数 token ID")
    if sequences.device != input_ids.device:
        raise ValueError("生成序列与 prompt 必须位于同一设备")
    expected_prompts = input_ids.repeat_interleave(num_generations, dim=0)
    if not torch.equal(sequences[:, :P], expected_prompts):
        raise ValueError("生成结果中的 prompt 或历史分组顺序不一致")

    sequence_scores = getattr(output, "sequences_scores", None)
    if (
        not isinstance(sequence_scores, torch.Tensor)
        or sequence_scores.shape != (expected_rows,)
        or not sequence_scores.is_floating_point()
        or not torch.isfinite(sequence_scores).all()
    ):
        raise ValueError("序列分数必须为有限浮点张量，形状为 [B*G]")
    if sequence_scores.device != sequences.device:
        raise ValueError("序列分数与生成序列必须位于同一设备")
    sequence_scores = sequence_scores.reshape(B, num_generations)
    if torch.any(sequence_scores[:, :-1] < sequence_scores[:, 1:]):
        raise ValueError("每条历史的候选必须按序列分数非增排列")

    flat_completion_ids = sequences[:, P:]
    flat_paths = flat_completion_ids.tolist()
    flat_item_ids = []
    for candidate_index, path in enumerate(flat_paths):
        if path[-1] != tokenizer.eos_token_id:
            raise ValueError(f"第{candidate_index}条候选未以 EOS 结束")
        try:
            following_tokens = trie.allowed_next(path)
        except ValueError as exc:
            raise ValueError(f"第{candidate_index}条候选不是合法 SID 完整路径") from exc
        if following_tokens:
            raise ValueError(f"第{candidate_index}条候选尚未走到路径终点")
        decoded = tokenizer.decode(
            path,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if not isinstance(decoded, str):
            raise ValueError(f"第{candidate_index}条候选未解码为字符串")
        sid = decoded.strip()
        if sid not in sid_to_item:
            raise ValueError(f"第{candidate_index}条候选 SID 无法反查商品")
        item_id = sid_to_item[sid]
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("反查表中的商品 ID 必须是非空字符串")
        flat_item_ids.append(item_id)

    completion_ids = flat_completion_ids.reshape(B, num_generations, 6)
    candidate_item_ids = [
        flat_item_ids[b * num_generations : (b + 1) * num_generations]
        for b in range(B)
    ]
    completion_mask = torch.ones_like(completion_ids)

    return {
        "prompt_ids": input_ids,
        "prompt_mask": attention_mask,
        "completion_ids": completion_ids,
        "completion_mask": completion_mask,
        "candidate_item_ids": candidate_item_ids,
        "sequence_scores": sequence_scores,
    }
