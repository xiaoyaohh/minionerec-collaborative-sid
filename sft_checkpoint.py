# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from sft_scheduler import build_sft_scheduler

def save_sft_checkpoint(
    checkpoint_dir,
    model,
    tokenizer,
    optimizer,
    epoch,
    optimizer_steps,
    train_config,
    history,
    shuffle_generator,
    scheduler,
):
    checkpoint_dir = Path(checkpoint_dir)
    temp_dir = checkpoint_dir.with_name(checkpoint_dir.name + ".tmp")
    if checkpoint_dir.exists() or temp_dir.exists():
        raise FileExistsError("最终目录或临时目录已存在")
    temp_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(temp_dir / "model")
    tokenizer.save_pretrained(temp_dir / "tokenizer")
    cuda_rng_states = []
    if torch.cuda.is_available():
        cuda_rng_states = torch.cuda.get_rng_state_all()
    training_state = {
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "optimizer_steps": optimizer_steps,
        "train_config": train_config,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "loader_rng_state": shuffle_generator.get_state(),
        "cuda_rng_states": cuda_rng_states,
        "scheduler_state": scheduler.state_dict(),
    }
    torch.save(training_state, temp_dir / "training_state.pt")
    temp_dir.rename(checkpoint_dir)

def load_sft_checkpoint(
    checkpoint_dir,
    expected_config=None,
    device="cpu",
):
    checkpoint_dir = Path(checkpoint_dir)
    state_path = checkpoint_dir / "training_state.pt"
    training_state = torch.load(
        state_path,
        map_location="cpu",
        weights_only=True,
    )
    saved_config = training_state["train_config"]
    saved_history = training_state["history"]
    if expected_config is not None:
        if expected_config != saved_config:
            raise ValueError("恢复配置与期望配置不一致")
    loaded_model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir / "model",
        local_files_only=True,
        dtype="auto",
    )
    loaded_model.to(device)
    loaded_tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_dir / "tokenizer",
        local_files_only=True,
        trust_remote_code=False,
    )

    vocab_size = len(loaded_tokenizer)
    input_weight = loaded_model.get_input_embeddings().weight
    output_weight = loaded_model.get_output_embeddings().weight
    if not (
        input_weight.shape[0] == output_weight.shape[0]
        == loaded_model.config.vocab_size == vocab_size
    ):
        raise ValueError("恢复后的模型词表尺寸与分词器不一致")
    if input_weight is not output_weight:
        raise ValueError("恢复后的输入输出权重共享未成立")
    loaded_optimizer = torch.optim.AdamW(
        loaded_model.parameters(),
        lr=saved_config["learning_rate"],
        weight_decay=saved_config["weight_decay"],
    )
    loaded_scheduler = build_sft_scheduler(
        loaded_optimizer,
        saved_config["total_steps"],
        saved_config["warmup_steps"],
    )
    loaded_optimizer.load_state_dict(training_state["optimizer_state"])
    loaded_scheduler.load_state_dict(training_state["scheduler_state"])
    loaded_model.train()
    restored_generator = torch.Generator()
    torch.set_rng_state(training_state["torch_rng_state"])
    restored_generator.set_state(training_state["loader_rng_state"])
    cuda_states = training_state["cuda_rng_states"]
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)
    return {
        "model": loaded_model,
        "tokenizer": loaded_tokenizer,
        "optimizer": loaded_optimizer,
        "shuffle_generator": restored_generator,
        "epoch": training_state["epoch"],
        "optimizer_steps": training_state["optimizer_steps"],
        "train_config": saved_config,
        "history": saved_history,
        "scheduler": loaded_scheduler,
    }
