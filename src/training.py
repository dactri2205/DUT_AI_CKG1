"""Packed next-token data, token-weighted training, and resumable checkpoints."""

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from .model import DecoderLM, ModelConfig


def read_model_config(path, tokenizer=None):
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    if tokenizer is not None:
        values.update(vocab_size=tokenizer.vocab_size, pad_id=tokenizer.PAD)
    return ModelConfig(**values)


def write_token_file(path, documents, tokenizer):
    """Pack BOS/document/EOS records as little-endian uint16 IDs."""
    if tokenizer.vocab_size > 65536:
        raise ValueError('Vocabulary exceeds uint16 token file format')
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    digest = hashlib.sha256()
    docs = tokens = 0
    try:
        with temp.open('xb') as out:
            for doc in documents:
                ids = tokenizer.encode(doc, bos=True, eos=True)
                raw = np.asarray(ids, dtype='<u2').tobytes()
                out.write(raw)
                digest.update(raw)
                docs += 1
                tokens += len(ids)
        if not docs:
            raise ValueError(f'Empty corpus for {path}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return {'documents': docs, 'tokens': tokens, 'sha256': digest.hexdigest()}


def load_corpus_info(directory, tokenizer):
    directory = Path(directory)
    info = json.loads((directory / 'corpus.json').read_text(encoding='utf-8'))
    if info['tokenizer_sha256'] != tokenizer.fingerprint:
        raise ValueError('Corpus tokenizer differs from supplied tokenizer')
    for split in ('train', 'validation'):
        path = directory / f'{split}.bin'
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if path.stat().st_size != 2 * info[split]['tokens'] or digest != info[split]['sha256']:
            raise ValueError(f'Corpus file differs from its manifest: {path}')
    return info


class PackedTokens:
    def __init__(self, path, seq_len, pad_id):
        self.tokens = np.memmap(path, dtype='<u2', mode='r')
        self.seq_len, self.pad_id = seq_len, pad_id
        if len(self.tokens) < 2:
            raise ValueError('At least two tokens are required')

    def __len__(self):
        return math.ceil((len(self.tokens) - 1) / self.seq_len)

    def batch(self, indices):
        rows = torch.full((len(indices), self.seq_len + 1), self.pad_id, dtype=torch.long)
        for row, index in zip(rows, indices):
            start = int(index) * self.seq_len
            values = self.tokens[start:start + self.seq_len + 1].astype(np.int64)
            row[:len(values)] = torch.from_numpy(values)
        return rows[:, :-1], rows[:, 1:]


@dataclass(frozen=True)
class TrainConfig:
    max_steps: int = 2000
    batch_size: int = 4
    accumulation: int = 4
    eval_every: int = 100
    eval_batches: int | None = 20
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    mixed_precision: bool = True
    seed: int = 42
    shuffle_without_replacement: bool = False

    def steps_per_epoch(self, train_blocks):
        return math.ceil(train_blocks / (self.batch_size * self.accumulation))

    @property
    def resume_settings(self):
        values = asdict(self)
        del values['max_steps']
        if not self.shuffle_without_replacement:
            del values['shuffle_without_replacement']
        return values


def loss_sum(model, inputs, targets):
    pad = model.config.pad_id
    logits = model(inputs, padding_mask=inputs.ne(pad))
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=pad, reduction='sum')


def tokenizer_info(tokenizer):
    return {'sha256': tokenizer.fingerprint, 'vocab_size': tokenizer.vocab_size,
            'bos_id': tokenizer.BOS, 'eos_id': tokenizer.EOS, 'pad_id': tokenizer.PAD}


def load_checkpoint(path, tokenizer):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['tokenizer'] != tokenizer_info(tokenizer):
        raise ValueError('Checkpoint tokenizer differs from supplied tokenizer')
    config = ModelConfig(**state['model_config'])
    if (config.vocab_size, config.pad_id) != (tokenizer.vocab_size, tokenizer.PAD):
        raise ValueError('Checkpoint model is incompatible with tokenizer')
    model = DecoderLM(config)
    model.load_state_dict(state['model'])
    return model, state


def _save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def _evaluate(model, dataset, settings, device, amp_dtype):
    model.eval()
    total_loss = 0.0
    tokens = 0
    stop = len(dataset)
    if settings.eval_batches is not None:
        stop = min(stop, settings.eval_batches * settings.batch_size)
    for start in range(0, stop, settings.batch_size):
        x, y = dataset.batch(range(start, min(start + settings.batch_size, stop)))
        tokens += int(y.ne(model.config.pad_id).sum())
        with torch.autocast(device.type, enabled=amp_dtype is not None, dtype=amp_dtype):
            total_loss += loss_sum(model, x.to(device), y.to(device)).item()
    return total_loss / tokens


def train(model, tokenizer, train_data, validation_data, settings, device, output_dir, log_path,
          *, corpus_info, resume=False):
    if min(settings.max_steps, settings.batch_size, settings.accumulation, settings.eval_every) < 1:
        raise ValueError('Training step and batch settings must be positive')
    if settings.eval_batches is not None and settings.eval_batches < 1:
        raise ValueError('Evaluation batch limit must be positive or None')
    device = torch.device(device)
    output_dir, log_path = Path(output_dir), Path(log_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = output_dir / 'last.pt'
    compatibility = {'settings': settings.resume_settings, 'corpus': corpus_info}
    amp_dtype = None
    if device.type == 'cuda' and settings.mixed_precision:
        with torch.cuda.device(device):
            bf16_supported = torch.cuda.is_bf16_supported(including_emulation=False)
        amp_dtype = torch.bfloat16 if bf16_supported else torch.float16
    compatibility['amp_dtype'] = str(amp_dtype)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    state = None
    if resume:
        loaded_model, state = load_checkpoint(last_path, tokenizer)
        if loaded_model.config != model.config or state['compatibility'] != compatibility:
            raise ValueError('Resume requires matching config, precision, tokenizer and corpus')
        model.load_state_dict(loaded_model.state_dict())
        del loaded_model
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)
    best, history, start_step = math.inf, [], 0
    if state is not None:
        optimizer.load_state_dict(state['optimizer'])
        if scaler.is_enabled():
            scaler.load_state_dict(state['scaler'])
        best, history, start_step = state['best_val_loss'], state['history'], state['step']
        del state
    pad = model.config.pad_id
    blocks_per_step = settings.batch_size * settings.accumulation
    steps_per_epoch = settings.steps_per_epoch(len(train_data))
    epoch_order = None
    for step in range(start_step + 1, settings.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if settings.shuffle_without_replacement:
            epoch, step_in_epoch = divmod(step - 1, steps_per_epoch)
            if epoch_order is None or step_in_epoch == 0:
                rng = torch.Generator().manual_seed(settings.seed + epoch)
                epoch_order = torch.randperm(len(train_data), generator=rng)
            start = step_in_epoch * blocks_per_step
            indices = epoch_order[start:start + blocks_per_step].split(settings.batch_size)
        else:
            rng = torch.Generator().manual_seed(settings.seed + step)
            indices = torch.randint(len(train_data), (settings.accumulation, settings.batch_size), generator=rng)
        batches = [train_data.batch(row) for row in indices]
        target_count = sum(int(y.ne(pad).sum()) for _, y in batches)
        batch_losses = []
        for x, y in batches:
            with torch.autocast(device.type, enabled=amp_dtype is not None, dtype=amp_dtype):
                summed = loss_sum(model, x.to(device), y.to(device))
            scaler.scale(summed / target_count).backward()
            batch_losses.append(summed.detach())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if step != 1 and step % settings.eval_every and step != settings.max_steps:
            continue
        train_loss = torch.stack(batch_losses).sum().item() / target_count
        val_loss = _evaluate(model, validation_data, settings, device, amp_dtype)
        train_ppl = math.exp(train_loss) if train_loss < 709 else math.inf
        val_ppl = math.exp(val_loss) if val_loss < 709 else math.inf
        entry = {'step': step, 'train_loss': train_loss, 'val_loss': val_loss,
                 'train_perplexity': train_ppl, 'val_perplexity': val_ppl}
        history.append(entry)
        print(f'{step:5d} | train {train_loss:.4f} | val {val_loss:.4f} | val ppl {val_ppl:.2f}')
        improved = val_loss < best
        best = min(best, val_loss)
        checkpoint = {'model_config': asdict(model.config), 'model': model.state_dict(),
                      'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                      'step': step, 'tokenizer': tokenizer_info(tokenizer), 'history': history,
                      'best_val_loss': best, 'compatibility': compatibility}
        if improved:
            _save_checkpoint(output_dir / 'best.pt', checkpoint)
        _save_checkpoint(last_path, checkpoint)
        with log_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entry))
            writer.writeheader()
            writer.writerows(history)
    return history
