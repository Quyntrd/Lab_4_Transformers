"""Архитектура трансформера из Lab_4_Transformers.ipynb."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

PAD = 0
MODEL_DIM = 256
DROPOUT = 0.1


# 3. Архитектура трансформера
class PosEmbedding(nn.Module):
    def __init__(self, dim, max_length):
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        dimensions = torch.arange(0, dim, 2, dtype=torch.float32)
        angles = positions / (10_000 ** (dimensions / dim))
        table = torch.empty(max_length, dim)
        table[:, 0::2] = angles.sin()
        table[:, 1::2] = angles.cos()
        self.register_buffer("table", table, persistent=False)

    def forward(self, ids):
        table = self.table[:ids.size(1)]
        return table.unsqueeze(0).masked_fill(ids.eq(PAD).unsqueeze(-1), 0)


class DotProductAttention(nn.Module):
    def forward(self, query, key, value, allowed):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)


class MultiHeadedAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("Размерность модели должна делиться на число голов")
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.attention = DotProductAttention()
        self.output = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, allowed):
        q = self.split_heads(self.query(query))
        k = self.split_heads(self.key(key))
        v = self.split_heads(self.value(value))
        attended = self.attention(q, k, v, allowed)
        merged = attended.transpose(1, 2).flatten(2)
        return self.dropout(self.output(merged))


def make_ffn(dim, experiment):
    activation = nn.GELU() if experiment.activation == "gelu" else nn.ReLU()
    return nn.Sequential(
        nn.Linear(dim, experiment.ffn_dim), activation, nn.Linear(experiment.ffn_dim, dim)
    )


class TransformerEncoderLayer(nn.Module):
    def __init__(self, dim, experiment, dropout):
        super().__init__()
        self.pre_ln = experiment.pre_ln
        self.attention = MultiHeadedAttention(dim, experiment.heads, dropout)
        self.ffn = make_ffn(dim, experiment)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, allowed):
        if self.pre_ln:
            normalized = self.norm1(x)
            x = x + self.attention(normalized, normalized, normalized, allowed)
            x = x + self.ffn(self.norm2(x))
        else:
            x = self.norm1(x + self.attention(x, x, x, allowed))
            x = self.norm2(x + self.ffn(x))
        return self.dropout(x)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, dim, experiment, dropout):
        super().__init__()
        self.pre_ln = experiment.pre_ln
        self.self_attention = MultiHeadedAttention(dim, experiment.heads, dropout)
        self.cross_attention = MultiHeadedAttention(dim, experiment.heads, dropout)
        self.ffn = make_ffn(dim, experiment)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, source_allowed, target_allowed):
        if self.pre_ln:
            normalized = self.norm1(x)
            x = x + self.self_attention(normalized, normalized, normalized, target_allowed)
            x = x + self.cross_attention(self.norm2(x), memory, memory, source_allowed)
            x = x + self.ffn(self.norm3(x))
        else:
            x = self.norm1(x + self.self_attention(x, x, x, target_allowed))
            x = self.norm2(x + self.cross_attention(x, memory, memory, source_allowed))
            x = self.norm3(x + self.ffn(x))
        return self.dropout(x)


class Seq2seqTransformer(nn.Module):
    def __init__(self, src_size, tgt_size, max_src, max_tgt, experiment, dim=MODEL_DIM,
                 dropout=DROPOUT):
        super().__init__()
        self.src_embedding = nn.Embedding(src_size, dim, padding_idx=PAD)
        self.tgt_embedding = nn.Embedding(tgt_size, dim, padding_idx=PAD)
        self.src_position = PosEmbedding(dim, max_src)
        self.tgt_position = PosEmbedding(dim, max_tgt)
        self.encoder = TransformerEncoderLayer(dim, experiment, dropout)
        self.decoder = TransformerDecoderLayer(dim, experiment, dropout)
        self.encoder_dropout = nn.Dropout(dropout)
        self.output = nn.Linear(dim, tgt_size)
        self.register_buffer(
            "causal", torch.ones(max_tgt, max_tgt, dtype=torch.bool).tril(), persistent=False
        )

    def encode(self, source):
        source_allowed = source.ne(PAD)[:, None, None, :]
        x = self.src_embedding(source) + self.src_position(source)
        memory = self.encoder_dropout(self.encoder(x, source_allowed))
        return memory, source_allowed

    def decode(self, target, memory, source_allowed):
        length = target.size(1)
        target_allowed = target.ne(PAD)[:, None, None, :] & self.causal[:length, :length]
        x = self.tgt_embedding(target) + self.tgt_position(target)
        return self.decoder(x, memory, source_allowed, target_allowed)

    def forward(self, source, target, keep):
        memory, source_allowed = self.encode(source)
        hidden = self.decode(target, memory, source_allowed)
        active = hidden.flatten(0, 1).index_select(0, keep)
        return self.output(active)


CONFIG = SimpleNamespace(**{'name': 'baseline', 'title': 'Базовая модель', 'activation': 'relu', 'pre_ln': False, 'ffn_dim': 2048, 'heads': 8})
