# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""Shared reserved SID vocabulary for all three SFT conditions.

Vocabulary construction and registration. No tokenizer is loaded automatically.
"""


def build_sid_tokens(n_codes=256):
    tokens = []
    for prefix in ["a","b","c","d"]:
        for code in range(n_codes):
            token = f"<{prefix}_{code}>"
            tokens.append(token)
    return tokens

def register_sid_tokens(tokenizer, n_codes=256):
    original_size = len(tokenizer)
    tokens = build_sid_tokens(n_codes)
    added_count = tokenizer.add_tokens(tokens, special_tokens=False)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    new_size = len(tokenizer)
    return {
        "original_vocab_size": original_size,
        "new_vocab_size": new_size,
        "num_added_tokens": added_count,
        "sid_tokens": tokens,
        "sid_token_ids": token_ids,
    }
