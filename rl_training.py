# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import copy
import math
import torch
from rl_generation import generate_rl_candidates
from rl_rewards import compute_ranking_rewards, compute_group_advantages
from rl_loss import get_completion_logps, compute_rl_loss
from rl_sft_aux import compute_sft_aux_loss


def train_rl_step(
    model,
    ref_model,
    tokenizer,
    batch,
    trie,
    sid_to_item,
    optimizer,
    device,
    num_generations,
    beta,
    max_grad_norm,
    sft_aux_weight=0.0,
    target_paths=None,
):
    if (isinstance(sft_aux_weight,bool) or not isinstance(sft_aux_weight,(int,float))
            or not math.isfinite(sft_aux_weight) or sft_aux_weight<0):
        raise ValueError('sft_aux_weight必须为非负有限数值')
    if sft_aux_weight>0 and target_paths is None:raise ValueError('SFT辅助训练缺少真实目标路径')
    model.train()
    ref_model.eval()
    optimizer.zero_grad(set_to_none=True)
    rollout = generate_rl_candidates(
        model = model,
        tokenizer = tokenizer,
        batch = batch,
        trie = trie,
        sid_to_item = sid_to_item,
        device = device,
        num_generations = num_generations
    )
    rewards = compute_ranking_rewards(
        candidate_item_ids = rollout["candidate_item_ids"],
        target_item_ids = batch["target_item_ids"]
    )["rewards"]
    advantages = compute_group_advantages(rewards)
    advantages = advantages.to(rollout["completion_ids"].device)
    with torch.no_grad():
        ref_per_token_logps = get_completion_logps(ref_model, rollout)
    per_token_logps = get_completion_logps(model, rollout)
    loss = compute_rl_loss(
        per_token_logps,
        ref_per_token_logps,
        advantages,
        rollout["completion_mask"],
        beta,
    )
    if not torch.isfinite(loss):
        raise ValueError("RL loss 出现 NaN 或 Inf")
    loss.backward()
    aux_loss=None
    if sft_aux_weight>0:
        # 先释放RL计算图，再算真实目标；两路梯度累加后共同裁剪，仅更新一次。
        aux_loss=compute_sft_aux_loss(model,batch,target_paths,device)
        if not torch.isfinite(aux_loss):raise ValueError('SFT辅助损失出现NaN或Inf')
        (sft_aux_weight*aux_loss).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_grad_norm,
        error_if_nonfinite=True,
    )

    optimizer.step()
    metrics = {
        "loss": loss.item(),
        "mean_reward": rewards.mean().item(),
        "active_group_rate": (advantages.abs().sum(dim=-1) > 0).float().mean().item(),        
        "grad_norm": grad_norm.item(),
    }
    if aux_loss is not None:
        metrics.update(rl_loss=loss.item(),sft_aux_loss=aux_loss.item(),
            weighted_sft_aux_loss=(sft_aux_weight*aux_loss.detach()).item(),
            sft_aux_weight=sft_aux_weight,aux_supervised_histories=len(batch['target_item_ids']),
            target_supervision_tokens=6*len(batch['target_item_ids']),
            loss=(loss.detach()+sft_aux_weight*aux_loss.detach()).item())
    return metrics
