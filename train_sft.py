# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch

def evaluate_sft_loss(model, loader, device="cpu"):
    if len(loader) == 0:
        raise ValueError("DataLoader是空的")
    model.eval()
    batches = 0
    samples = 0
    loss = 0.0
    supervised_tokens = 0
    with torch.no_grad():
        for batch in loader:
            if "labels" not in batch:
                raise ValueError("'labels'不存在")
            n_tokens = (batch["labels"][:, 1:] != -100).sum().item()
            if n_tokens == 0:
                raise ValueError("有效token数为0")
            device_batch = {}
            for name, tensor in batch.items():
                device_batch[name] = tensor.to(device)
            outputs = model(**device_batch, use_cache=False)
            loss_value = outputs.loss.item()
            loss += loss_value * n_tokens
            supervised_tokens += n_tokens
            samples += batch["input_ids"].shape[0]
            batches += 1
        
    return {
        "loss": loss/supervised_tokens,                # 按监督 token 数加权后的整轮损失
        "supervised_tokens": supervised_tokens,    # 有效目标 token 总数
        "samples": samples,               # 实际处理的样本总数
        "batches": batches,               # 实际处理的批次数
    }

def train_sft_epoch(
    model,
    loader,
    optimizer,
    device="cpu",
    grad_accum_steps=1,
    max_grad_norm=1.0,
    scheduler=None,
):
    if len(loader) == 0:
        raise ValueError("DataLoader是空的")
    if not (grad_accum_steps > 0 and isinstance(grad_accum_steps, int)):
        raise ValueError("累计步数非正")
    if max_grad_norm is not None and max_grad_norm <= 0:
        raise ValueError("max_grad_norm 必须是正数或 None")
    model.train()
    loss = 0.0
    supervised_tokens = 0
    samples = 0
    batches = 0
    optimizer_steps = 0
    group_tokens = 0     
    accum_grad_steps = 0
    optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        if "labels" not in batch:
            raise ValueError("'labels'不存在")
        n_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        if n_tokens == 0:
            raise ValueError("有效token数为0")
        device_batch = {}
        for name, tensor in batch.items():
            device_batch[name] = tensor.to(device)
        outputs = model(**device_batch, use_cache=False)
        weighted_loss = outputs.loss * n_tokens
        weighted_loss.backward()
        loss += weighted_loss.item()
        group_tokens += n_tokens
        samples += batch["input_ids"].shape[0]
        batches += 1
        accum_grad_steps += 1
        if accum_grad_steps >= grad_accum_steps or batches == len(loader):
            supervised_tokens += group_tokens
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_tokens)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=max_grad_norm,
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            group_tokens = 0
            accum_grad_steps = 0

    return {
        "loss": loss / supervised_tokens,           # 整轮按监督 token 加权的平均损失
        "supervised_tokens": supervised_tokens,
        "samples": samples,
        "batches": batches,               # 微批次数
        "optimizer_steps": optimizer_steps,       # 真正更新参数的次数
    }
