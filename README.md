# Decoder-only LLM bằng PyTorch

Đồ án gồm byte-level BPE, Transformer decoder-only, sinh tự hồi quy và KV cache động. Notebook có bốn phần với hướng dẫn tiếng Việt và mặc định chạy với dữ liệu offline. Mã tái sử dụng nằm trong `src/`.

## Môi trường và kernel VS Code

Dùng Python 3.11 trở lên. Mở thư mục gốc dự án trong VS Code và cài extension Python, Jupyter. Chạy các lệnh sau trong PowerShell, rồi chọn `.venv/Scripts/python.exe` trong **Select Kernel** của notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Để dùng GPU, cài bản PyTorch CUDA phù hợp với driver theo trình chọn của PyTorch. Notebook tìm thư mục gốc bằng cách dò lên từ thư mục làm việc của kernel, nên có thể chạy từ thư mục dự án hoặc `notebooks/`. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

## Chạy notebook

Mở [llm_end_to_end.ipynb](notebooks/llm_end_to_end.ipynb) và bấm **Run All** để chạy cả bốn phần. Mọi tùy chọn chạy nằm trong cell **Cấu hình chạy** ở đầu notebook. Có thể chạy từng cell theo thứ tự từ trên xuống.

| Phần | Mặc định | Thiết lập để chạy với TinyStories hoặc cấu hình chính |
| --- | --- | --- |
| 01 · Dữ liệu và tokenizer | Train BPE trên 4 truyện offline, giữ 2 truyện validation riêng và kiểm tra round-trip. | Bật `USE_TINYSTORIES`. Mặc định đọc tối đa 20.000 truyện train, 1.000 validation, học BPE từ tối đa 2.000 truyện đầu của train. |
| 02 · Transformer và huấn luyện | CPU FP32, kiểm tra forward/backward, causal mask, padding, overfit, save/load và resume. | Bật `RUN_PRETRAIN`. Nếu chưa có `data/tinystories/`, bật cả `USE_TINYSTORIES` trong cùng lượt chạy. Cấu hình mặc định có 2.000 bước, tối đa 16.384.000 target. Để tiếp tục, bật thêm `RESUME_PRETRAIN` và tăng `max_steps` trong `PRETRAIN_SETTINGS` đến mốc tổng mong muốn. |
| 03 · Sinh và KV cache | Kiểm tra logits, greedy, sampling, EOS, reset và 2176 vị trí với mô hình smoke. | Bật `GENERATION_USE_PRETRAINED` để sinh từ `checkpoints/tinystories/best.pt`. |
| 04 · Profiling | CPU FP32, prompt 16–128 token, sinh 8 token. | Bật `FULL_PROFILE` để đo cấu hình chính. `PROFILE_DEVICE='auto'` chọn CUDA khi có. Bật thêm `PROFILE_USE_PRETRAINED` để đo checkpoint TinyStories và xuất kết quả theo bước và SHA-256 của checkpoint. |

Phần 02 dùng `corpus.json` để kiểm tra fingerprint và hash hai file token trước pretrain. Khi resume, giữ nguyên corpus, tokenizer, kiến trúc và các tham số huấn luyện, ngoại trừ `max_steps`. Đặt `USE_TINYSTORIES=False` để dùng lại bộ token đã tạo.

### Cấu hình mô hình

| Thuộc tính | [Chính](configs/main.json) | [Smoke](configs/smoke.json) |
| --- | ---: | ---: |
| Chiều rộng mô hình | 256 | 32 |
| Số head × head dimension | 8 × 32 | 2 × 16 |
| Số layer | 6 | 2 |
| Chiều ẩn SwiGLU | 768 | 64 |
| Vocabulary mục tiêu, gồm BOS/EOS/PAD | 8192 | 320 |
| Sequence length huấn luyện | 512 | 24 |
| Vị trí tối đa | 2176 | 2176 |

Với vocabulary mục tiêu, mô hình chính có **9.309.440 tham số**. Khi BPE dừng sớm, kích thước vocabulary thực được dùng cho embedding và đầu ra. RoPE dùng vị trí 0–2175, đủ cho prompt 2048 và 128 vị trí tiếp theo. Cần đánh giá riêng chất lượng sinh ở ngữ cảnh dài hơn 512 token.

### Đầu ra

| Thư mục | Nội dung |
| --- | --- |
| `data/smoke/`, `data/tinystories/` | `tokenizer.json`, token IDs dạng `uint16` little-endian của từng split và `corpus.json`. |
| `checkpoints/smoke/`, `checkpoints/tinystories/` | `last.pt` ở mốc đánh giá gần nhất và `best.pt` theo validation loss. Checkpoint gồm cấu hình, model, optimizer, GradScaler nếu dùng FP16, bước, fingerprint tokenizer và lịch sử loss. |
| `results/smoke/`, `results/pretrain/` | `train.csv` có loss và perplexity. `training.png` hiển thị diễn biến loss. |
| `results/profiling/<cấu hình>/` | `runs.csv`, `summary.csv`, `benchmark.json` và `benchmark.png`. CPU có VRAM N/A. |
| `results/executed_notebooks/llm_end_to_end.ipynb` | Bản notebook sau khi thực thi smoke để kiểm tra đầu ra và biểu đồ. |

## Đối chiếu và kiểm chứng

| Yêu cầu | File hoặc cell | Kết quả đã kiểm chứng |
| --- | --- | --- |
| Định danh TinyStories, schema, train/validation, giới hạn mẫu, offline | Phần 01 · Cấu hình nguồn, `tinystories_splits` trong [tokenizer.py](src/tokenizer.py) | Xác minh schema `text: string` và đọc thực tế 2 truyện mỗi split qua streaming. Quy trình chuẩn bị offline ghi 119 token train và 81 token validation. |
| BPE tự viết, tie-break, biên tài liệu, thứ tự merge, token đặc biệt và UTF-8 | Phần 01 · Học merges, [tokenizer.py](src/tokenizer.py) | Vocabulary offline 287/320. Round-trip tiếng Anh, tiếng Việt, xuống dòng, khoảng trắng và emoji. Save/load giữ nguyên ID. 250 phép đối chiếu BPE với bản tham chiếu đếm cặp trực tiếp đều đạt. |
| Decoder-only theo kích thước đề bài, RoPE, RMSNorm, SwiGLU, causal multi-head attention và residual | Phần 02 · Forward/backward, [model.py](src/model.py), [main.json](configs/main.json) | Shape logits, gradient hữu hạn, kiểm tra sửa token tương lai và padding đều đạt. Mô hình chính FP16 xử lý được 2176 vị trí trên GPU. |
| Dịch target, CE trên logits, AdamW, clip, accumulation, mixed precision, log và overfit | Phần 02 · Overfit và pretrain, [training.py](src/training.py) | CPU FP32 overfit hai batch, loss **5,6612 → 0,0509**. Một bước CUDA BF16 với chiều rộng/chiều dài huấn luyện chính và vocabulary offline đạt. Validation loss hữu hạn. |
| Best checkpoint, save/load, resume và ngân sách bước | Phần 02 · Overfit và pretrain, [training.py](src/training.py) | Resume từ bước 3 lên 5. Trọng số nạp từ `last.pt` khớp từng phần tử, `best.pt` khớp validation loss thấp nhất. |
| Greedy, temperature, top-k, EOS và sinh với cache bật/tắt | Phần 03 · Greedy, sampling và EOS, [generation.py](src/generation.py) | Greedy bật/tắt trùng ID trên smoke. Chạy sampling top-k và kiểm tra dừng EOS, đủ bước khi tắt EOS. |
| Cache động, append nhiều token, RoPE offset, causal/padding mask, reset và kiểm tra shape/dtype/device/giới hạn | Phần 03 · Đối chiếu logits, [kv_cache.py](src/kv_cache.py), [model.py](src/model.py) | Sai lệch tuyệt đối lớn nhất `1,04e-7` với CPU FP32 smoke. Kiểm tra thêm GPU trên mô hình chính cho `0,00122` FP16 và `0,00781` BF16 với dung sai tương ứng `0,003` và `0,015`. Phát hiện được batch và dtype lệch. Kiểm tra reset và vượt độ dài đạt. |
| Benchmark đồng điều kiện, warm-up, số lượt, đồng bộ CUDA, VRAM nền và peak, trạng thái OOM | Phần 04 · Đo hiệu năng, [profiling.py](src/profiling.py) | Hoàn thành **40/40 lượt** đo GPU FP16 với trọng số ngẫu nhiên, prompt 128/512/1024/2048, batch 1 và 128 token mới. Cả tám cấu hình đều có 5 lượt đo, không có OOM. Smoke CPU đã chạy đủ 40 lượt, VRAM N/A. |
| CSV/JSON, biểu đồ, mean/std và phân tích | Phần 04 · Đọc kết quả, `results/profiling/` | Có CSV từng lượt, bảng mean/std, JSON và biểu đồ với error bars. Tên thư mục phân biệt smoke/chính và random/pretrained. |
| Notebook hợp lệ và chạy từ kernel mới | Cả bốn phần | Kiểm tra bằng `nbformat.validate` và chạy toàn bộ notebook gộp bằng `nbclient`, với thư mục làm việc là `notebooks/`. |

Nguồn schema TinyStories. [Train](https://huggingface.co/datasets/roneneldan/TinyStories/viewer/default/train) · [Validation](https://huggingface.co/datasets/roneneldan/TinyStories/viewer/default/validation)

### Kết quả GPU với trọng số ngẫu nhiên

Đo trên NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch `2.6.0+cu124`, FP16, một lượt warm-up mỗi cấu hình. Mỗi ô lần lượt ghi **cache tắt → bật**. Dữ liệu từng lượt và độ lệch chuẩn nằm trong [summary.csv](results/profiling/main_random_cuda_float16/summary.csv) và [benchmark.json](results/profiling/main_random_cuda_float16/benchmark.json). [Biểu đồ](results/profiling/main_random_cuda_float16/benchmark.png)

| Prompt | First token (ms) | Next token (ms) | Decode (token/s) | End-to-end (token/s) | Peak allocated (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 9,08 → 9,05 | 8,17 → 7,82 | 122,43 → 127,87 | 122,32 → 127,71 | 31,30 → 28,89 |
| 512 | 9,61 → 14,03 | 7,89 → 7,73 | 126,88 → 129,43 | 126,66 → 128,61 | 54,68 → 46,68 |
| 1024 | 11,71 → 16,53 | 14,94 → 7,93 | 66,94 → 126,19 | 67,05 → 125,11 | 115,21 → 99,97 |
| 2048 | 42,69 → 57,65 | 43,61 → 7,94 | 22,93 → 125,99 | 22,94 → 120,11 | 332,30 → 304,93 |

Tại 2048 token, cache tăng decode throughput **5,49×** và tăng thời gian ra token đầu khoảng **15 ms** trong lần đo này. Ở 128–512 token, lợi ích decode chỉ khoảng 2–4% và cùng cỡ với biến thiên giữa các lượt. Peak allocated giảm trong cả bốn cấu hình đã đo, với nền xấp xỉ 25,9 MiB. Phần cache mở rộng bằng `torch.cat` cấp phát và sao chép tensor khi append. Peak còn phụ thuộc vào tensor attention, dtype, thiết bị và cách triển khai.

Pretrain TinyStories đầy đủ, benchmark bằng checkpoint pretrained và đánh giá chất lượng ngữ cảnh dài chưa chạy. Kết quả GPU trên đo hiệu năng thực thi của mô hình chính với trọng số ngẫu nhiên.
