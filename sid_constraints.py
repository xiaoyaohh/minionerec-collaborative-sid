# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
from transformers.generation import LogitsProcessor



class TokenTrie:
    def __init__(self,token_sequences):
        self.root = {}
        for sequence in token_sequences:
            node = self.root
            for token_id in sequence:
                if token_id not in node:
                    node[token_id] = {}
                node = node[token_id]

    def allowed_next(self, prefix):
        node = self.root
        for token_id in prefix:
            if token_id not in node:
                raise ValueError("该路径不存在")
            node = node[token_id]
        return sorted(node.keys())


def build_sid_constraints(sid_index, tokenizer):
    if not sid_index:
        raise ValueError("sid_index是空的")
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer没有EOS ID")
    token_sequences = []
    sid_to_item = {}
    for id in sid_index:
        parts = sid_index[id]
        if not (
            isinstance(parts, list)
            and len(parts) == 4
            and all(isinstance(part, str) for part in parts)
        ):
            raise ValueError(f"商品{id}对应SID必须是四段字符串列表")
        sid = "".join(sid_index[id])
        if sid in sid_to_item:
            raise ValueError(f"反查表sid_to_item中已有{sid}")
        sid_ids = tokenizer.encode(sid, add_special_tokens=False)
        response_ids = tokenizer.encode(
            sid + "\n",
            add_special_tokens=False,
        )
        if not (len(sid_ids) == 4 and len(response_ids) == 5):
            raise ValueError("sid_ids或response_dis长度不对")
        sequence = response_ids + [tokenizer.eos_token_id]
        token_sequences.append(sequence)
        sid_to_item[sid] = id
    Trie = TokenTrie(token_sequences)
    return (Trie,sid_to_item)


class SIDLogitsProcessor(LogitsProcessor):
    def __init__(self,trie,prompt_length):
        super().__init__()
        self.trie = trie
        if prompt_length <= 0:
            raise ValueError("prompt_length需为正")
        self.prompt_length = prompt_length
    def __call__(self, input_ids, scores):
        if not (isinstance(input_ids, torch.Tensor) and input_ids.dim() == 2):
            raise ValueError("input_ids不是二维张量")
        if not (isinstance(scores, torch.Tensor) and scores.dim() == 2):
            raise ValueError("scores不是二维张量")
        if input_ids.shape[0] != scores.shape[0]:
            raise ValueError("input_ids和scores行数不同")
        if input_ids.shape[1] < self.prompt_length:
            raise ValueError(f"input_ids的长度应至少达到{self.prompt_length}")
        mask = torch.full_like(scores,float("-inf"))
        for row,ids in enumerate(input_ids):
            prefix = ids[self.prompt_length:].tolist()
            allowed = self.trie.allowed_next(prefix)
            if not allowed:
                raise ValueError("已结束的路径不能继续扩展")
            mask[row,allowed] = 0
        return scores + mask
