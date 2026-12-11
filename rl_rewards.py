# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch



def compute_ranking_rewards(candidate_item_ids, target_item_ids):
    mask = torch.tensor([
        [item == target_item_ids[i] for item in candidates]
        for i, candidates in enumerate(candidate_item_ids)
    ], dtype=torch.bool)
    hit_rewards = mask.float()

    j = torch.arange(1, mask.shape[1] + 1, dtype=torch.float32, device=mask.device)
    d_j = 1 / torch.log2(j + 1)
    pos_discount = d_j.unsqueeze(0).expand(mask.shape[0], -1)
    group_total_discount = pos_discount.sum(dim = 1, keepdim=True)
    negative_rewards = -pos_discount / group_total_discount
    group_has_hit = mask.any(dim=1, keepdim=True)
    rank_rewards = negative_rewards * (~mask) * group_has_hit

    return {
        "hit_rewards": hit_rewards,
        "rank_rewards": rank_rewards,
        "rewards": hit_rewards + rank_rewards,
    }

def compute_group_advantages(rewards, eps=1e-4):
    group_advantages = rewards - rewards.mean(dim=1, keepdim=True)
    group_advantages = group_advantages / (rewards.std(dim=1, correction=1, keepdim=True) + eps)
    return group_advantages
