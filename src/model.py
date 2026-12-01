"""Decoder-only Transformer implemented with basic PyTorch operations."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .kv_cache import KVCache


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    head_dim: int = 32
    ffn_hidden: int = 768
    train_seq_len: int = 512
    max_seq_len: int = 2176
    pad_id: int = 258

    def __post_init__(self):
        if (min(self.d_model, self.n_heads, self.n_layers, self.head_dim, self.ffn_hidden) < 1
                or self.d_model != self.n_heads * self.head_dim or self.head_dim % 2):
            raise ValueError('Invalid attention or feed-forward dimensions')
        if not 0 <= self.pad_id < self.vocab_size or not 0 < self.train_seq_len <= self.max_seq_len:
            raise ValueError('Invalid vocabulary or sequence length')


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class RoPE(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, positions, dtype):
        exponents = torch.arange(0, self.head_dim, 2, device=positions.device) / self.head_dim
        angles = positions.float()[:, None] * (10000.0 ** -exponents)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    @staticmethod
    def rotate(x, cos, sin):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_heads
        self.head_dim = config.head_dim
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x, rotary, allowed, cache, layer):
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Store compact tensors so prefill does not retain the entire QKV projection.
        cos, sin = (table.to(q.dtype) for table in rotary)
        q, k = RoPE.rotate(q, cos, sin), RoPE.rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.append(layer, k, v.contiguous())
        scores = q @ k.transpose(-2, -1) * (self.head_dim ** -0.5)
        scores.masked_fill_(~allowed, torch.finfo(scores.dtype).min)
        softmax_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        weights = scores.softmax(dim=-1, dtype=softmax_dtype).to(v.dtype)
        # A query before any valid key has zero attention output.
        attended = (weights @ v) * allowed.any(dim=-1, keepdim=True)
        output = self.output(attended.transpose(1, 2).reshape(batch, length, width))
        return output, (k, v)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_value = nn.Linear(config.d_model, 2 * config.ffn_hidden, bias=False)
        self.output = nn.Linear(config.ffn_hidden, config.d_model, bias=False)

    def forward(self, x):
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model)
        self.attention = CausalAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(self, x, rotary, allowed, cache, layer):
        attention, kv = self.attention(self.attention_norm(x), rotary, allowed, cache, layer)
        x = x + attention
        return x + self.ffn(self.ffn_norm(x)), kv


class DecoderLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.rope = RoPE(config.head_dim)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize)
        with torch.no_grad():
            self.embedding.weight[config.pad_id].zero_()

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def new_cache(self):
        c = self.config
        return KVCache(c.n_layers, c.n_heads, c.head_dim, c.max_seq_len)

    def forward(self, ids, *, padding_mask=None, cache=None, last_only=False):
        if ids.ndim != 2 or ids.size(0) == 0 or ids.size(1) == 0 or ids.dtype != torch.long:
            raise ValueError('ids must be non-empty [batch, length] torch.long')
        if cache is not None:
            if self.training or torch.is_grad_enabled():
                raise ValueError('KV cache requires evaluation with gradients disabled')
            c = self.config
            if (cache.n_layers, cache.n_heads, cache.head_dim) != (c.n_layers, c.n_heads, c.head_dim):
                raise ValueError('Cache layout differs from model')
        past = 0 if cache is None else cache.length
        total = past + ids.size(1)
        if total > self.config.max_seq_len:
            raise ValueError('Model context limit exceeded')
        if padding_mask is not None and (padding_mask.shape != ids.shape
                                        or padding_mask.dtype != torch.bool
                                        or padding_mask.device != ids.device):
            raise ValueError('padding_mask must be boolean and match current ids')
        key_mask = padding_mask
        if past:
            previous = cache.layers[0][0]
            if previous.size(0) != ids.size(0) or previous.device != ids.device:
                raise ValueError('KV cache batch or device changed. Reset the cache first.')
            if cache.key_mask is not None or padding_mask is not None:
                previous_mask = cache.key_mask
                if previous_mask is None:
                    previous_mask = ids.new_ones((ids.size(0), past), dtype=torch.bool)
                current_mask = torch.ones_like(ids, dtype=torch.bool) if padding_mask is None else padding_mask
                key_mask = torch.cat((previous_mask, current_mask), dim=1)
        keys = torch.arange(total, device=ids.device)
        queries = keys[past:]
        allowed = (keys[None, :] <= queries[:, None])[None, None, :, :]
        if key_mask is not None:
            allowed = allowed & key_mask[:, None, None, :]
        x = self.embedding(ids)
        rotary = self.rope(queries, x.dtype)
        layers = []
        for layer, block in enumerate(self.blocks):
            x, kv = block(x, rotary, allowed, cache, layer)
            if cache is not None:
                layers.append(kv)
        logits = self.lm_head(self.norm(x[:, -1:] if last_only else x))
        if cache is not None:
            if not past and key_mask is not None:
                key_mask = key_mask.clone()
            cache.layers, cache.length, cache.key_mask = layers, total, key_mask
        return logits
