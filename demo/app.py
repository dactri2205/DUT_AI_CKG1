"""Serve a local browser demo for the project's trained language models."""

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch

# Support `python demo/app.py` from the project root and IDE launchers.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generation import generate
from src.lora import load_lora_weights
from src.tokenizer import ByteBPE
from src.training import load_checkpoint, tokenizer_info

TOKENIZER_PATH = ROOT / 'data/tinystories_full/tokenizer.json'
BASE_PATH = ROOT / 'checkpoints/tinystories_full_100m_restart/best.pt'
POSTTRAINING_DIR = ROOT / 'checkpoints/posttraining_100m'
LORA_SFT_PATH = POSTTRAINING_DIR / 'lora_sft_best.pt'
INDEX_PATH = Path(__file__).with_name('index.html')
MODELS = ('base', 'full_sft', 'lora_sft', 'dpo')
MAX_PROMPT_CHARS = 16000
MAX_BODY_BYTES = 256 * 1024


class Demo:
    def __init__(self, device):
        self.device = device
        self.lock = Lock()

    @lru_cache(maxsize=2)
    def load_model(self, variant):
        checkpoint = None if variant == 'base' else POSTTRAINING_DIR / f'{variant}_best.pt'
        paths = (TOKENIZER_PATH, BASE_PATH)
        if checkpoint is not None:
            paths += (checkpoint,)
        if variant == 'dpo':
            paths += (LORA_SFT_PATH,)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f'Thiếu tệp {path.relative_to(ROOT)}.')

        tokenizer = ByteBPE.load(TOKENIZER_PATH)
        model, base_state = load_checkpoint(BASE_PATH, tokenizer)
        del base_state
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            with BASE_PATH.open('rb') as handle:
                base_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
            lora = state['lora']
            if (state['experiment'] != variant or state['base_sha256'] != base_sha256
                    or state['tokenizer'] != tokenizer_info(tokenizer)
                    or (lora is None) != (variant == 'full_sft')):
                raise RuntimeError(f'Checkpoint {checkpoint.name} không khớp cấu hình mô hình.')
            if variant == 'dpo':
                with LORA_SFT_PATH.open('rb') as handle:
                    reference_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
                if state['reference_sha256'] != reference_sha256:
                    raise RuntimeError('Checkpoint DPO không khớp checkpoint LoRA SFT hiện tại.')
            if lora is None:
                model.load_state_dict(state['weights'])
            else:
                load_lora_weights(model, state['weights'], **lora)
        return model.to(self.device).eval(), tokenizer

    def complete(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Dữ liệu gửi lên phải là một đối tượng JSON.')
        prompt = payload.get('prompt')
        variant = payload.get('model')
        max_new_tokens = payload.get('max_new_tokens')
        use_cache = payload.get('use_cache')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError('Nhập prompt từ 1 đến 16.000 ký tự.')
        if variant not in MODELS:
            raise ValueError('Mô hình được chọn không hợp lệ.')
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('Số token mới phải là số nguyên dương.')
        if not isinstance(use_cache, bool):
            raise ValueError('Chọn bật hoặc tắt KV cache.')

        prompt = prompt.strip()
        if variant != 'base':
            # Match the instruction format and context window used in posttraining.
            prompt = f'Instruction:\n{prompt}\nResponse:\n'

        with self.lock:
            model, tokenizer = self.load_model(variant)
            ids = tokenizer.encode(prompt, bos=True)
            context = model.config.max_seq_len
            if variant != 'base':
                context = min(512, context)
            remaining = context - len(ids)
            if remaining < 1:
                raise ValueError(f'Prompt đã dùng {len(ids)}/{context} token. '
                                 'Hãy rút ngắn prompt để có chỗ sinh văn bản.')
            if max_new_tokens > remaining:
                raise ValueError(f'Prompt đã dùng {len(ids)}/{context} token. '
                                 f'Nhập tối đa {remaining} token mới hoặc rút ngắn prompt.')
            inputs = torch.tensor([ids], dtype=torch.long, device=self.device)
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            start = perf_counter()
            output = generate(model, inputs, max_new_tokens, use_cache=use_cache,
                              eos_id=tokenizer.EOS)[0].tolist()
            elapsed_ms = round((perf_counter() - start) * 1000)
            return {'text': tokenizer.decode(output).strip(),
                    'tokens': len(output), 'elapsed_ms': elapsed_ms}


def make_handler(demo):
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, content, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, data):
            content = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_content(status, content, 'application/json; charset=utf-8')

        def do_GET(self):
            if self.path != '/':
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_content(HTTPStatus.OK, INDEX_PATH.read_bytes(), 'text/html; charset=utf-8')

        def do_POST(self):
            if self.path != '/generate':
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('Yêu cầu phải dùng application/json.')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError('Kích thước yêu cầu không hợp lệ.')
                payload = json.loads(self.rfile.read(length))
                result = demo.complete(payload)
            except (UnicodeError, json.JSONDecodeError):
                self.send_json(HTTPStatus.BAD_REQUEST, {'error': 'JSON không hợp lệ.'})
            except ValueError as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            except FileNotFoundError as exc:
                self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {'error': str(exc)})
            except (RuntimeError, OSError) as exc:
                self.log_error('%s', exc)
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                               {'error': 'Không chạy được mô hình. Xem chi tiết trong terminal.'})
            else:
                self.send_json(HTTPStatus.OK, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('--port phải nằm trong khoảng 0–65535.')
    cuda_available = torch.cuda.is_available()
    if args.device == 'cuda' and not cuda_available:
        parser.error('CUDA không khả dụng. Hãy dùng --device cpu.')
    device = ('cuda' if cuda_available else 'cpu') if args.device == 'auto' else args.device
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(Demo(torch.device(device)))) as server:
        print(f'Mở http://127.0.0.1:{server.server_port}  ({device.upper()})', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
