"""Decoder-only Transformer with RMSNorm, RoPE, SwiGLU, GQA, and tied embeddings."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization without bias or mean centering."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


def precompute_rope_tables(
    head_dim: int, max_seq_len: int, base: float = 10_000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cosine and sine tables of shape ``(max_seq_len, head_dim // 2)``."""
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_embedding(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings to pairs of adjacent dimensions.

    Args:
        x: Tensor of shape ``(batch, heads, seq_len, head_dim)``.
        cos, sin: Tables of shape ``(>= seq_len, head_dim // 2)``.
    """
    seq_len = x.size(-2)
    cos_slice = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated_even = even * cos_slice - odd * sin_slice
    rotated_odd = even * sin_slice + odd * cos_slice
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head (or grouped-query) causal self-attention with RoPE."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_embedding(q, cos, sin)
        k = apply_rotary_embedding(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.resid_drop(self.o_proj(attn_out))


class SwiGLU(nn.Module):
    """Gated feed-forward network using SiLU activation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden_dim = cfg.swiglu_hidden_dim()
        self.gate_proj = nn.Linear(cfg.d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.drop(self.down_proj(gated))


class DecoderBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniGPT(nn.Module):
    """Compact CPU-friendly decoder-only language model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        # When embeddings are tied, omit a separate lm_head module so the
        # state_dict and parameter count contain exactly one copy of the matrix.
        self.lm_head: Optional[nn.Linear] = (
            None
            if cfg.tie_embeddings
            else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        )

        self.apply(self._init_weights)
        resid_std = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=resid_std)

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_tables(head_dim, cfg.context_length, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        seq_len = input_ids.size(1)
        if seq_len > self.rope_cos.size(0):
            cos, sin = precompute_rope_tables(
                self.cfg.d_model // self.cfg.n_heads, seq_len, self.cfg.rope_base
            )
            cos = cos.to(device=input_ids.device)
            sin = sin.to(device=input_ids.device)
        else:
            cos, sin = self.rope_cos, self.rope_sin

        x = self.emb_drop(self.token_emb(input_ids))
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.final_norm(x)

        logits = (
            F.linear(x, self.token_emb.weight)
            if self.lm_head is None
            else self.lm_head(x)
        )
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        if trainable_only:
            params = (p for p in params if p.requires_grad)
        seen = set()
        total = 0
        for p in params:
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total
