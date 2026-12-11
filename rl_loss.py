# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch


def get_completion_logps(model, rollout):
    prompt_ids = rollout["prompt_ids"]
    prompt_mask = rollout["prompt_mask"]
    completion_ids = rollout["completion_ids"]
    completion_mask = rollout["completion_mask"]

    B, G, C = completion_ids.shape
    flaten_completion_ids = completion_ids.reshape(-1, C)
    flaten_completion_mask = completion_mask.reshape(-1, C)
    expanded_prompt_ids = prompt_ids.repeat_interleave(G, dim=0)
    expanded_prompt_mask = prompt_mask.repeat_interleave(G, dim=0)
    input_ids = torch.cat([expanded_prompt_ids, flaten_completion_ids], dim=1)
    attention_mask = torch.cat([expanded_prompt_mask, flaten_completion_mask], dim=1)
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        logits_to_keep=C + 1,
        use_cache=False,
    )
    logits = output.logits[:,:-1,:]
    soft_logits = torch.log_softmax(logits.float(), dim=-1)
    flaten_completion_ids = flaten_completion_ids.unsqueeze(-1)
    logps = torch.gather(soft_logits, dim=-1, index=flaten_completion_ids)
    per_token_logps = logps.squeeze(-1).reshape(B, G, C)
    return per_token_logps

def compute_rl_loss(
    per_token_logps,
    ref_per_token_logps,
    advantages,
    completion_mask,
    beta,
):
    u = torch.exp(per_token_logps - per_token_logps.detach())
    policy = -u * advantages.unsqueeze(-1)

    log_prob_diff = ref_per_token_logps - per_token_logps
    kl_penalty = torch.exp(log_prob_diff) - log_prob_diff - 1.0

    per_token_loss = policy + beta * kl_penalty
    group_loss = (per_token_loss * completion_mask).sum(dim=-1) / completion_mask.sum(dim=-1)
    loss = group_loss.mean()
    return loss
