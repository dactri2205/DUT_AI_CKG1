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
from src.tokenizer import ByteBPE
from src.training import load_checkpoint, tokenizer_info

TOKENIZER_PATH = ROOT / 'data/tinystories_full/tokenizer.json'
BASE_PATH = ROOT / 'checkpoints/tinystories_full_100m_restart/best.pt'
SFT_PATH = ROOT / 'checkpoints/posttraining_100m/full_sft_best.pt'
INDEX_PATH = Path(__file__).with_name('index.html')
MODELS = ('base', 'full_sft')
MAX_BODY_BYTES = 16384


class Demo:
    def __init__(self, device):
        self.device = device
        self.lock = Lock()

    @lru_cache(maxsize=len(MODELS))
    def load_model(self, variant):
        paths = (TOKENIZER_PATH, BASE_PATH)
        if variant == 'full_sft':
            paths += (SFT_PATH,)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f'Thiếu tệp {path.relative_to(ROOT)}.')

        tokenizer = ByteBPE.load(TOKENIZER_PATH)
        model, base_state = load_checkpoint(BASE_PATH, tokenizer)
        del base_state
        if variant == 'full_sft':
            state = torch.load(SFT_PATH, map_location='cpu', weights_only=True)
            with BASE_PATH.open('rb') as handle:
                base_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
            if (state['lora'] is not None or state['base_sha256'] != base_sha256
                    or state['tokenizer'] != tokenizer_info(tokenizer)):
                raise RuntimeError('Checkpoint Full SFT không khớp mô hình nền hoặc tokenizer.')
            model.load_state_dict(state['weights'])
        return model.to(self.device).eval(), tokenizer

    def complete(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Dữ liệu gửi lên phải là một đối tượng JSON.')
        prompt = payload.get('prompt')
        variant = payload.get('model')
        max_new_tokens = payload.get('max_new_tokens')
        use_cache = payload.get('use_cache')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1600:
            raise ValueError('Nhập prompt từ 1 đến 1.600 ký tự.')
        if variant not in MODELS:
            raise ValueError('Mô hình được chọn không hợp lệ.')
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 96:
            raise ValueError('Số token mới phải từ 1 đến 96.')
        if not isinstance(use_cache, bool):
            raise ValueError('Chọn bật hoặc tắt KV cache.')

        prompt = prompt.strip()
        if variant == 'full_sft':
            # Match the instruction format and context window used in posttraining.
            prompt = f'Instruction:\n{prompt}\nResponse:\n'

        with self.lock:
            model, tokenizer = self.load_model(variant)
            ids = tokenizer.encode(prompt, bos=True)
            context = model.config.max_seq_len
            if variant == 'full_sft':
                context = min(512, context)
            if len(ids) + max_new_tokens > context:
                raise ValueError(f'Prompt và đầu ra vượt {context} token. Hãy rút ngắn prompt.')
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
