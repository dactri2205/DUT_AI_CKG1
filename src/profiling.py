"""Matched generation timing and CUDA memory measurement."""

import gc
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd
import torch

from .generation import generate


METRICS = {
    'first_token_ms': 'First Token Latency (ms)',
    'next_token_ms': 'Next Token Latency (ms)',
    'decode_tokens_per_s': 'Decode throughput (token/s)',
    'e2e_tokens_per_s': 'End-to-end throughput (token/s)',
    'peak_allocated_mib': 'Peak VRAM allocated (MiB)',
    'peak_reserved_mib': 'Peak VRAM reserved (MiB)',
    'baseline_allocated_mib': 'VRAM nền allocated (MiB)',
    'extra_allocated_mib': 'VRAM allocated tăng thêm (MiB)',
}


def benchmark(model, *, prompt_lengths, max_new_tokens, repeats, warmups, weights, mode, seed=42):
    if max_new_tokens < 2 or repeats < 1 or warmups < 1:
        raise ValueError('Timing requires at least two generated tokens, one repeat and one warm-up')
    parameter = next(model.parameters())
    device = parameter.device
    cuda = device.type == 'cuda'
    mib = 1024 ** 2
    model.eval()

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def release():
        gc.collect()
        if cuda:
            synchronize()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    metadata = {'profile': mode, 'weights': weights, 'device': str(device),
                'device_name': torch.cuda.get_device_name(device) if cuda else 'CPU',
                'torch_version': str(torch.__version__), 'dtype': str(parameter.dtype),
                'cpu_threads': torch.get_num_threads(), 'vram': 'CUDA' if cuda else 'N/A',
                'model_config': asdict(model.config), 'batch_size': 1, 'eos_stop': False,
                'max_new_tokens': max_new_tokens, 'warmups': warmups, 'repeats': repeats,
                'prompt_lengths': list(prompt_lengths), 'seed': seed}
    rng = torch.Generator().manual_seed(seed)
    rows = []
    for length in metadata['prompt_lengths']:
        prompt = torch.randint(256, (1, length), generator=rng).to(device)
        assert prompt.shape == (1, length)
        for use_cache in (False, True):
            phase, repeat = 'warmup', None
            baseline = None
            try:
                for _ in range(warmups):
                    warm = generate(model, prompt, max_new_tokens, use_cache=use_cache)
                    synchronize()
                    del warm
                phase = 'measure'
                for repeat in range(1, repeats + 1):
                    release()
                    timestamps = []

                    def mark_token():
                        synchronize()
                        timestamps.append(perf_counter())

                    synchronize()
                    baseline = torch.cuda.memory_allocated(device) / mib if cuda else None
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(device)
                    start = perf_counter()
                    result = generate(model, prompt, max_new_tokens, use_cache=use_cache, on_token=mark_token)
                    assert result.shape == (1, max_new_tokens) and len(timestamps) == max_new_tokens
                    end = timestamps[-1]
                    first = timestamps[0] - start
                    decode = end - timestamps[0]
                    peak = torch.cuda.max_memory_allocated(device) / mib if cuda else None
                    reserved = torch.cuda.max_memory_reserved(device) / mib if cuda else None
                    rows.append(dict(prompt_length=length, use_cache=use_cache, repeat=repeat,
                                     status='ok', phase=phase, first_token_ms=1000 * first,
                                     next_token_ms=1000 * decode / (max_new_tokens - 1),
                                     decode_tokens_per_s=(max_new_tokens - 1) / decode,
                                     e2e_tokens_per_s=max_new_tokens / (end - start),
                                     peak_allocated_mib=peak, peak_reserved_mib=reserved,
                                     baseline_allocated_mib=baseline,
                                     extra_allocated_mib=peak - baseline if cuda else None))
                    del result
            except torch.cuda.OutOfMemoryError:
                rows.append(dict(prompt_length=length, use_cache=use_cache, repeat=repeat,
                                 status='OOM', phase=phase, baseline_allocated_mib=baseline))
            finally:
                release()
        del prompt
    return metadata, rows


def save_results(output_dir, metadata, rows):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ['prompt_length', 'use_cache', 'repeat', 'status', 'phase', *METRICS]
    frame = pd.DataFrame(rows).reindex(columns=columns)
    flat_metadata = {**metadata, 'model_config': json.dumps(metadata['model_config'], sort_keys=True),
                     'prompt_lengths': json.dumps(metadata['prompt_lengths'])}
    frame.assign(**flat_metadata).to_csv(output_dir / 'runs.csv', index=False)
    keys = ['prompt_length', 'use_cache']
    ok = frame[frame['status'] == 'ok'].copy()
    ok[list(METRICS)] = ok[list(METRICS)].apply(pd.to_numeric)
    summary = ok.groupby(keys).agg(repeats_ok=('status', 'size'), **{
        f'{metric}_{stat}': (metric, stat) for metric in METRICS for stat in ('mean', 'std')
    })
    counts = frame.groupby(keys)['status'].agg(oom=lambda values: (values == 'OOM').sum())
    summary = counts.join(summary).reset_index()
    summary['status'] = summary['oom'].map(lambda count: 'OOM' if count else 'ok')
    summary.assign(**flat_metadata).to_csv(output_dir / 'summary.csv', index=False)
    payload = {'config': metadata, 'runs': rows, 'summary': json.loads(summary.to_json(orient='records'))}
    (output_dir / 'benchmark.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    return summary


def plot_results(summary, metadata, path):
    metrics = ('decode_tokens_per_s', 'e2e_tokens_per_s', 'first_token_ms', 'next_token_ms',
               'peak_allocated_mib')
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for axis, metric in zip(axes.flat, metrics):
        for use_cache, label in ((False, 'Tắt cache'), (True, 'Bật cache')):
            means, stds = f'{metric}_mean', f'{metric}_std'
            rows = summary[summary['use_cache'] == use_cache].dropna(subset=[means])
            if not rows.empty:
                errors = rows[stds].to_numpy(dtype=float) if rows[stds].notna().any() else None
                axis.errorbar(rows['prompt_length'], rows[means], yerr=errors,
                              marker='o', capsize=4, label=label)
        if axis.has_data():
            axis.legend()
        else:
            label = 'N/A trên CPU' if metric == 'peak_allocated_mib' and metadata['vram'] == 'N/A' else 'Không có lượt đo thành công'
            axis.text(0.5, 0.5, label, ha='center', va='center', transform=axis.transAxes)
        axis.set_xticks(metadata['prompt_lengths'])
        axis.set_xlabel('Độ dài prompt (token)')
        axis.set_ylabel(METRICS[metric])
        axis.grid(alpha=0.25)
    axes.flat[-1].set_visible(False)
    figure.suptitle(f"{metadata['profile']} · {metadata['weights']} · {metadata['device_name']}")
    figure.savefig(path, dpi=150)
    return figure
