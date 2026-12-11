# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
"""Convert final RQ indices to stable four-token item SIDs.

No checkpoint loading, model training, or file export happens on import.
"""


def build_sid_index(indices, n_codes=256):
    sid_dict = {}
    group_counts = {}
    rows = indices.tolist()
    for item_id, codes in enumerate(rows):
        key = tuple(codes)
        count = group_counts.get(key,0)
        if count >= n_codes:
            raise ValueError("碰撞组超过消歧容量")
        sid_tokens = [
            f"<a_{codes[0]}>",
            f"<b_{codes[1]}>",
            f"<c_{codes[2]}>",
            f"<d_{count}>",
        ]
        sid_dict[f"{item_id}"] = sid_tokens
        group_counts[key] = count + 1
    return sid_dict
