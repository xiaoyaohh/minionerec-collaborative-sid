# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch


def train_one_batch(model, batch, optimizer, criterion):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch["history"],batch["lengths"])
    loss = criterion(logits,batch["targets"])
    if torch.isfinite(loss):
        pass
    else:
        raise ValueError("损失出现 NaN 或无穷值")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0,
    )
    if torch.isfinite(grad_norm):
        pass
    else:
        raise ValueError("梯度范数出现 NaN 或无穷值")
    optimizer.step()
    return {
        "loss": loss.item(),
        "grad_norm": grad_norm.item(),
    }

def train_one_epoch(model, loader, optimizer, criterion):
    total_loss = 0.0
    sample_count = 0
    batch_count = 0
    for batch in loader:
        batch_stats = train_one_batch(model, batch, optimizer, criterion)
        batch_loss = batch_stats["loss"]
        total_loss += batch_loss * batch["targets"].shape[0]
        sample_count += batch["targets"].shape[0]
        batch_count += 1
    return {
        "mean_loss": total_loss / sample_count,
        "samples": sample_count,
        "batches": batch_count,
    }

def evaluate_teacher(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    sample_count = 0
    batch_count = 0
    hits = 0
    ndcg_sum = 0.0

    with torch.no_grad():
        for batch in loader:
            logits = model(batch["history"], batch["lengths"])
            loss = criterion(logits, batch["targets"])
            if torch.isfinite(loss):
                pass
            else:
                raise ValueError("损失出现 NaN 或无穷值")
            
            total_loss += loss.item() * batch["targets"].shape[0]
            sample_count += batch["targets"].shape[0]
            batch_count += 1
            
            top_ids = logits.topk(k=10, dim=1).indices
            batch_metrics = compute_ranking_sums(
                top_ids,
                batch["targets"],
            )
            hits += batch_metrics["hits"]
            ndcg_sum += batch_metrics["ndcg_sum"]

    return {
        "mean_loss": total_loss / sample_count,
        "recall10": hits / sample_count,
        "ndcg10": ndcg_sum / sample_count,
        "samples": sample_count,
        "batches": batch_count,
    }

def compute_ranking_sums(top_ids,targets):
    matches = top_ids == targets.unsqueeze(1)
    match_pos = matches.float()
    hits = matches.any(dim=1).sum().item()
    samples = matches.shape[0]
    K = matches.shape[1]
    ranks = torch.arange(
        1,
        K + 1,
        device=top_ids.device,
        dtype=torch.float32,
    )
    weights = match_pos*(torch.log2(ranks + 1))**(-1)
    ndcg_sum = weights.sum().item()
    return{
        "hits": hits,
        "ndcg_sum": ndcg_sum,
        "samples": samples
    }
