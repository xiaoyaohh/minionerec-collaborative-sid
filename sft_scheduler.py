# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
from torch.optim.lr_scheduler import LambdaLR


def build_sft_scheduler(optimizer, total_steps, warmup_steps):
    if not (isinstance(total_steps, int) and total_steps > 0):
        raise ValueError("total_steps不是正整数")
    if not (isinstance(warmup_steps, int)):
        raise ValueError("warmup_steps不是整数")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps 必须满足 0 <= warmup_steps < total_steps")
    def lr_scale(step):
        if 0 <= step < warmup_steps:
            return step/warmup_steps
        elif warmup_steps <= step < total_steps:
            return (total_steps-step)/(total_steps-warmup_steps)
        else:
            return 0
    return LambdaLR(optimizer, lr_lambda=lr_scale)
