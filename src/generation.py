"""Autoregressive greedy decoding and sampling."""

import math

import torch


@torch.inference_mode()
def generate(model, prompt, max_new_tokens, *, use_cache=True, eos_id=None,
             temperature=None, top_k=None, generator=None, on_token=None):
    """Return only new IDs. Prompts are unpadded and share a length within a batch.

    Once a row reaches EOS, subsequent output positions for that row repeat EOS.
    Setting eos_id=None disables early stopping. on_token runs after each new ID.
    """
    if (prompt.ndim != 2 or prompt.size(0) == 0 or prompt.size(1) == 0
            or prompt.dtype != torch.long or max_new_tokens < 0):
        raise ValueError('Expected non-empty [batch, length] long prompt and nonnegative generation length')
    if prompt.size(1) + max_new_tokens > model.config.max_seq_len:
        raise ValueError('Prompt plus new tokens exceeds model context')
    if eos_id is not None and not 0 <= eos_id < model.config.vocab_size:
        raise ValueError('EOS is outside model vocabulary')
    if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Sampling temperature must be positive and finite')
    if top_k is not None and (temperature is None or not 1 <= top_k <= model.config.vocab_size):
        raise ValueError('Top-k requires sampling and must be within vocabulary size')
    model.eval()
    batch, prompt_len = prompt.shape
    tokens = prompt.new_empty((batch, prompt_len + max_new_tokens))
    tokens[:, :prompt_len].copy_(prompt)
    cache = model.new_cache() if use_cache else None
    done = torch.zeros(batch, dtype=torch.bool, device=prompt.device) if eos_id is not None else None
    end = prompt_len
    for step in range(max_new_tokens):
        inputs = tokens[:, end - 1:end] if use_cache and step else tokens[:, :end]
        logits = model(inputs, cache=cache, last_only=True)[:, 0]
        if temperature is None:
            chosen = logits.argmax(dim=-1)
        else:
            scores = logits.float() / temperature
            if top_k is None:
                chosen = torch.multinomial(scores.softmax(dim=-1), 1, generator=generator).squeeze(1)
            else:
                scores, candidates = scores.topk(top_k, dim=-1)
                index = torch.multinomial(scores.softmax(dim=-1), 1, generator=generator)
                chosen = candidates.gather(1, index).squeeze(1)
        del logits
        if done is not None:
            chosen = chosen.masked_fill(done, eos_id)
            done = done | chosen.eq(eos_id)
        tokens[:, end] = chosen
        end += 1
        if on_token is not None:
            on_token()
        if done is not None and done.all().item():
            break
    return tokens[:, prompt_len:end]
