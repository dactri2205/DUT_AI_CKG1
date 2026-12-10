"""LoRA adapters for the query and value slices of the fused QKV projection."""

import torch
from torch import nn


LORA_KEYS = ('q_a.weight', 'q_b.weight', 'v_a.weight', 'v_b.weight')


class QVLoRA(nn.Module):
    def __init__(self, projection, rank, alpha):
        super().__init__()
        width = projection.in_features
        if projection.out_features != 3 * width or not 0 < rank <= width or alpha <= 0:
            raise ValueError('Kích thước QKV, LoRA rank hoặc alpha không hợp lệ.')
        self.projection = projection.requires_grad_(False)
        self.scale = alpha / rank
        self.q_a = nn.Linear(width, rank, bias=False)
        self.q_b = nn.Linear(rank, width, bias=False)
        self.v_a = nn.Linear(width, rank, bias=False)
        self.v_b = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)

    def forward(self, x):
        q, k, v = self.projection(x).chunk(3, dim=-1)
        q = q + self.scale * self.q_b(self.q_a(x))
        v = v + self.scale * self.v_b(self.v_a(x))
        return torch.cat((q, k, v), dim=-1)


def attach_lora(model, rank, alpha):
    model.requires_grad_(False)
    for block in model.blocks:
        block.attention.qkv = QVLoRA(block.attention.qkv, rank, alpha)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert len(trainable) == 4 * len(model.blocks)
    assert all(name.endswith(LORA_KEYS) for name in trainable)


def load_lora_weights(model, weights, rank, alpha):
    attach_lora(model, rank, alpha)
    expected = {name for name, _ in model.named_parameters() if name.endswith(LORA_KEYS)}
    if expected != set(weights):
        raise RuntimeError('Checkpoint thiếu hoặc thừa trọng số LoRA.')
    model.load_state_dict(weights, strict=False)
