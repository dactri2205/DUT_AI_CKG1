"""Per-request dynamic K/V storage, committed after a successful forward."""

import torch


class KVCache:
    def __init__(self, n_layers, n_heads, head_dim, max_seq_len):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.reset()

    def reset(self):
        self.layers = [None] * self.n_layers
        self.length = 0
        self.key_mask = None

    def append(self, layer, key, value):
        """Build the appended tensors without mutating the committed cache."""
        if (key.ndim != 4 or key.shape != value.shape or key.shape[1] != self.n_heads
                or key.shape[3] != self.head_dim or key.size(2) == 0):
            raise ValueError('Invalid K/V shape')
        if value.device != key.device or value.dtype != key.dtype:
            raise ValueError('K/V device or dtype mismatch')
        if self.length + key.size(2) > self.max_seq_len:
            raise ValueError('KV cache length limit exceeded')
        old = self.layers[layer]
        if old is None:
            return key, value
        if (old[0].size(0) != key.size(0) or old[0].device != key.device
                or old[0].dtype != key.dtype):
            raise ValueError('KV cache batch, device or dtype changed. Reset the cache first.')
        return torch.cat((old[0], key), dim=2), torch.cat((old[1], value), dim=2)
