# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
from sft_tokens import register_sid_tokens



def prepare_sft_model(model, tokenizer, n_codes=256):
    original_tokenizer_size = len(tokenizer)
    input_layer = model.get_input_embeddings()
    original_input_shape = tuple(input_layer.weight.shape)
    added_tokenizer = register_sid_tokens(tokenizer, n_codes=n_codes)
    new_size = added_tokenizer["new_vocab_size"]
    model.resize_token_embeddings(new_size)
    new_input_shape = tuple(model.get_input_embeddings().weight.shape)
    output_layer = model.get_output_embeddings()
    new_output_shape = tuple(output_layer.weight.shape)
    rows_match = (
        new_input_shape[0] == new_output_shape[0]
        == new_size == model.config.vocab_size
    )
    hidden_match = (
        new_input_shape[1] == new_output_shape[1]
        == original_input_shape[1]
    )

    if not (rows_match and hidden_match):
        raise ValueError("输入输出形状对不齐")
    if not input_layer.weight is output_layer.weight:
        raise ValueError("权重共享未成立")

    return {
        "original_tokenizer_size": original_tokenizer_size,
        "new_tokenizer_size": new_size,
        "num_added_tokens": added_tokenizer["num_added_tokens"],
        "original_input_shape": original_input_shape,
        "new_input_shape": new_input_shape,
        "new_output_shape": new_output_shape,
        "weights_tied": True,
    }
