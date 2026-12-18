"""Transformer pieces and the structured attention mask used by the VLA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class SelfAttention(nn.Module):
    """Multi-head self-attention on a joint token sequence with a supplied mask."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, n, d)
        return self.out(y)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block shared by all token types."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(1, int(dim * mlp_ratio))
        self.norm1 = RMSNorm(dim)
        self.attn = SelfAttention(dim, n_heads, dropout)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), attn_mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


def build_structured_attention_mask(
    n_video: int,
    n_mask: int,
    n_instruction: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build the [1, 1, N, N] additive-free boolean mask for our token layout.

    Token order is ``[video latents | mask queries | instruction prefix]``.
    ``True`` means "this query may attend to this key".

    * video tokens only see video tokens (bidirectional);
    * mask queries see video tokens and other mask queries, never text;
    * instruction tokens see video, mask tokens and *past/current* instructions
      (causal language-model attention).

    This block structure is the core "transformer modification" of the project:
    the two output queries read a shared video memory, but they cannot leak into
    each other where that would make training trivially inconsistent.
    """
    total = n_video + n_mask + n_instruction
    allowed = torch.zeros(total, total, dtype=torch.bool, device=device)
    v = slice(0, n_video)
    m = slice(n_video, n_video + n_mask)
    i = slice(n_video + n_mask, total)
    allowed[v, v] = True
    allowed[m, v] = True
    allowed[m, m] = True
    allowed[i, v] = True
    allowed[i, m] = True
    allowed[i, i] = torch.tril(torch.ones(n_instruction, n_instruction, dtype=torch.bool, device=device))
    return allowed.unsqueeze(0).unsqueeze(0)
