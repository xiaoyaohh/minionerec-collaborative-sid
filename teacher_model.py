# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
from torch import nn

from SASRecModules_ori import (
    MultiHeadAttention,
    PositionwiseFeedForward,
)


class SASRecTeacher(nn.Module):
    def __init__(
        self,
        n_items,
        max_length=10,
        hidden_size=32,
        dropout=0.3,
        num_heads=1,
    ):
        super().__init__()

        self.n_items = n_items
        self.max_length = max_length
        self.hidden_size = hidden_size

        self.item_embeddings = nn.Embedding(
            n_items + 1, hidden_size
        )
        nn.init.normal_(
            self.item_embeddings.weight, mean=0, std=0.01
        )

        self.positional_embeddings = nn.Embedding(
            max_length, hidden_size
        )
        self.emb_dropout = nn.Dropout(dropout)

        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)

        self.mh_attn = MultiHeadAttention(
            hidden_size, hidden_size, num_heads, dropout
        )
        self.feed_forward = PositionwiseFeedForward(
            hidden_size, hidden_size, dropout
        )
        self.s_fc = nn.Linear(hidden_size, n_items)

    def encode_sequence(self, seq, valid_mask):
        normalized = self.ln_1(seq)
        attended = self.mh_attn(normalized, seq)
        encoded = self.feed_forward(self.ln_2(attended))
        encoded = encoded * valid_mask
        return self.ln_3(encoded)

    def forward(self, history, lengths):
        # 1. 查询商品嵌入和位置嵌入，并相加。
        position_ids = torch.arange(
            history.shape[1],
            device=history.device,
        )
        item_emb = self.item_embeddings(history)
        pos_emb = self.positional_embeddings(position_ids)
        seq = item_emb + pos_emb.unsqueeze(0)
        # 2. 对相加结果应用 self.emb_dropout。
        seq = self.emb_dropout(seq)
        # 3. 构造 valid_mask，屏蔽填充位置。
        valid_mask = (history != self.n_items).unsqueeze(-1)
        seq = seq * valid_mask
        # 4. 调用 self.encode_sequence(seq, valid_mask)。
        encode_seq = self.encode_sequence(seq,valid_mask)
        # 5. 根据 lengths - 1，取各样本最后有效位置。
        batch_indices = torch.arange(history.shape[0],device=history.device)
        last_positions = encode_seq[batch_indices,lengths-1]
        # 6. 经过 self.s_fc，返回 [B, n_items] 的分数。
        logits = self.s_fc(last_positions)
        return logits
