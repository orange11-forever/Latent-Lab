"""训练、字符快照探针和回放共用的因果 Transformer。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        mask = torch.ones(block_size, block_size).tril().view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, attentions: list | None = None) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_head, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        scores = scores.masked_fill(self.mask[:, :, :length, :length] == 0, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        if attentions is not None:
            attentions.append(probs.detach())
        y = (self.drop(probs) @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attentions: list | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attentions)
        return x + self.mlp(self.ln2(x))


class CharTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layer: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    @classmethod
    def from_spec(cls, spec: dict) -> CharTransformer:
        model = spec["model"]
        return cls(
            vocab_size=spec["input"]["vocab_size"], d_model=model["d_model"],
            n_layer=model["n_layer"], n_head=model["n_head"],
            block_size=spec["config"]["block_size"], dropout=model.get("dropout", 0.0),
        )

    def _logits(self, idx: torch.Tensor, states: list | None = None, attentions: list | None = None):
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        if states is not None:
            states.append(x.detach())
        for block in self.blocks:
            x = block(x, attentions)
            if states is not None:
                states.append(x.detach())
        return self.head(self.ln_f(x))

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self._logits(idx)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def forward_with_states(self, idx: torch.Tensor):
        states: list[torch.Tensor] = []
        attentions: list[torch.Tensor] = []
        logits = self._logits(idx, states, attentions)
        return logits, states, attentions

    def layer_groups(self) -> list[tuple[str, list[nn.Parameter]]]:
        groups = [("embed", list(self.tok_emb.parameters()) + list(self.pos_emb.parameters()))]
        for i, block in enumerate(self.blocks):
            groups.append((f"L{i}.attn", list(block.ln1.parameters()) + list(block.attn.parameters())))
            groups.append((f"L{i}.mlp", list(block.ln2.parameters()) + list(block.mlp.parameters())))
        groups.append(("head", list(self.ln_f.parameters()) + list(self.head.parameters())))
        return groups

    def restore_weights(self, state: dict) -> None:
        # v0.2 additionally serialized the deterministic triangular masks.
        masks = {f"blocks.{i}.attn.mask" for i in range(len(self.blocks))}
        learned = {k: v for k, v in state.items() if k not in masks}
        if any(not isinstance(v, torch.Tensor) or not v.is_floating_point() for v in learned.values()):
            raise ValueError("检查点中的模型参数必须为浮点张量")
        self.load_state_dict(learned, strict=True)
