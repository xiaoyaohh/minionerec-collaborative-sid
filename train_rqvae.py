# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
import numpy as np
from torch.nn import functional as F
def _constrained_kmeans(*args, **kwargs):
    from k_means_constrained import KMeansConstrained
    return KMeansConstrained(*args, **kwargs)

from rqvae_model import compute_diversity_loss,sample_positive_indices


@torch.no_grad()
def build_codebook_groups(model, n_groups=10, seed=42):
    labels = []
    for level,layer in enumerate(model.rq.layers):
        weights = layer.embedding.weight
        codebook_np = weights.detach().cpu().numpy()
        kmeans_constrained = _constrained_kmeans(
            n_clusters = n_groups,
            size_min = min(layer.n_codes // (n_groups * 2), 10),
            size_max = 6 * n_groups,
            n_init = 10,
            max_iter = 10,
            n_jobs = 1,
            random_state = seed + level, 
        )
        clusterer = kmeans_constrained.fit(codebook_np)
        layer_labels = torch.tensor(
            clusterer.labels_,
            device=weights.device,
            dtype=torch.long
            )
        labels.append(layer_labels)
    return labels
        

def compute_rqvae_loss(
    model,
    features,
    outputs,
    code_groups,
    teacher_vectors,
    supported,
    diversity_weight=1e-4,
    collaborative_weight=0.0,
):
    recon_loss = F.mse_loss(outputs["reconstructed"],features)
    vq_loss = outputs["vq_loss"]
    div_loss = []
    for level,layer in enumerate(model.rq.layers):
        indices = outputs["indices"][:,level]
        positive_indices = sample_positive_indices(indices,code_groups[level])
        layer_div_loss = compute_diversity_loss(
            layer.embedding.weight,
            indices,
            positive_indices
            )
        div_loss.append(layer_div_loss)
    diversity_loss = torch.stack(div_loss).mean()
    cf_loss = compute_collaborative_loss(
        outputs["quantized"],
        teacher_vectors,
        supported,
    )
    loss = (
        recon_loss
        + vq_loss
        + diversity_weight * diversity_loss
        + collaborative_weight * cf_loss
    )
    return {
        "loss": loss,
        "recon_loss": recon_loss,
        "vq_loss": vq_loss,
        "diversity_loss": diversity_loss,
        "cf_loss": cf_loss,
    }

def compute_collaborative_loss(
    quantized,
    teacher_vectors,
    supported,
):
    quantized = quantized[supported]
    teacher_vectors = teacher_vectors[supported]
    M = quantized.shape[0]
    if M < 2:
        return quantized.sum() * 0.0
    logits = quantized @ teacher_vectors.detach().t()
    labels = torch.arange(M, device=quantized.device)
    loss = F.cross_entropy(logits,labels)
    return loss

def train_one_batch(
    model,
    batch,
    optimizer,
    code_groups,
    teacher_table,
    support_table,
    diversity_weight=1e-4,
    collaborative_weight=0.0,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    item_ids = batch["item_id"]
    features = batch["features"]
    teacher_batch = teacher_table[item_ids]
    supported_batch = support_table[item_ids]
    outputs = model(features, use_sinkhorn=True)
    stats = compute_rqvae_loss(
        model,
        features,
        outputs,
        code_groups,
        teacher_batch,
        supported_batch,
        diversity_weight,
        collaborative_weight,
    )
    loss = stats["loss"]
    if not torch.isfinite(loss).item():
        raise ValueError("总损失出现 NaN 或无穷值")
    loss.backward()
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all().item():
            raise ValueError("参数梯度出现 NaN 或无穷值")
    optimizer.step()
    return {
        name: value.item()
        for name, value in stats.items()
    }

def train_one_epoch(
    model,
    loader,
    optimizer,
    teacher_table,
    support_table,
    epoch,
    seed=42,
    n_groups=10,
    diversity_weight=1e-4,
    collaborative_weight=0.0,
):
    group_seed = seed + (epoch - 1) * model.num_levels
    code_groups = build_codebook_groups(model, n_groups, group_seed)
    batches = 0
    samples = 0
    loss = 0.0
    recon_loss = 0.0
    vq_loss = 0.0
    diversity_loss = 0.0
    cf_loss = 0.0
    for batch in loader:
        batch_samples = batch["features"].shape[0]
        batch_stats = train_one_batch(
            model,
            batch,
            optimizer,
            code_groups,
            teacher_table,
            support_table,
            diversity_weight=diversity_weight,
            collaborative_weight=collaborative_weight,
        )
        recon_loss += batch_stats["recon_loss"]*batch_samples
        vq_loss += batch_stats["vq_loss"]*batch_samples
        diversity_loss += batch_stats["diversity_loss"]*batch_samples
        cf_loss += batch_stats["cf_loss"]*batch_samples
        loss += batch_stats["loss"] * batch_samples
        samples += batch_samples
        batches += 1
    recon_loss = recon_loss / samples
    vq_loss = vq_loss / samples
    diversity_loss = diversity_loss /samples
    cf_loss = cf_loss / samples
    loss = loss / samples
    return {
        "loss": loss,
        "recon_loss": recon_loss,
        "vq_loss": vq_loss,
        "diversity_loss": diversity_loss,
        "cf_loss": cf_loss,
        "samples": samples,         
        "batches": batches,         
    }

@torch.no_grad()
def build_shuffled_teacher(
    teacher_table,
    support_table,
    seed=2718,
):
    shuffled_table = teacher_table.clone()
    all_ids = torch.arange(teacher_table.shape[0],device=teacher_table.device)
    supported_ids = all_ids[support_table]
    rng = np.random.RandomState(seed)
    source_ids_np = rng.permutation(
        supported_ids.cpu().numpy()
    )
    source_ids = torch.tensor(source_ids_np,dtype=torch.long,device=teacher_table.device)
    shuffled_table[supported_ids] = teacher_table[source_ids]
    return {
        "teacher_table": shuffled_table,
        "supported_ids": supported_ids,
        "source_ids": source_ids,
    }
