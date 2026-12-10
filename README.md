# Transformer decoder-only gần 100 triệu tham số bằng PyTorch

Đồ án xây dựng và tiền huấn luyện từ đầu một mô hình ngôn ngữ tự hồi quy với **99.635.840 tham số**. Mã nguồn tự triển khai tokenizer byte-level BPE, các khối Transformer decoder-only, vòng lặp huấn luyện và sinh văn bản với KV cache động. Mô hình được khởi tạo ngẫu nhiên và học dự đoán token kế tiếp trên TinyStories.

## Kiến trúc mô hình

Mỗi khối decoder dùng causal multi-head self-attention với RoPE, hai lớp RMSNorm, SwiGLU và kết nối residual. Token embedding và lớp chiếu logits có ma trận trọng số riêng. [Mã nguồn mô hình](src/model.py) · [Tokenizer](src/tokenizer.py)

| Thuộc tính | [Cấu hình chính](configs/main.json) | [Smoke test](configs/smoke.json) |
| --- | ---: | ---: |
| Số lớp decoder | 16 | 2 |
| Chiều rộng mô hình | 640 | 32 |
| Số head × chiều mỗi head | 10 × 64 | 2 × 16 |
| Chiều ẩn SwiGLU | 2.048 | 64 |
| Vocabulary mục tiêu, gồm BOS/EOS/PAD | 8.192 | 320 |
| Độ dài chuỗi huấn luyện | 512 | 24 |
| Số vị trí tối đa | 2.176 | 2.176 |

Số **99.635.840** được đếm trực tiếp từ mô hình có vocabulary 8.192 token. Khi tokenizer BPE dừng trước kích thước mục tiêu, embedding và lớp chiếu logits dùng kích thước vocabulary thực tế. Giới hạn 2.176 vị trí cho phép thử prompt 2.048 token và sinh thêm 128 token. Chất lượng sinh ở ngữ cảnh dài hơn 512 token cần được đánh giá riêng.

## Cài đặt

Dùng Python 3.11 trở lên. Từ thư mục gốc dự án, chạy trong PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Trong VS Code, cài extension Python và Jupyter rồi chọn `.venv\Scripts\python.exe` trong **Select Kernel**. Nếu dùng GPU, chọn bản PyTorch có CUDA phù hợp với driver. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

## Chạy notebook

Mở [llm_end_to_end.ipynb](notebooks/llm_end_to_end.ipynb), chỉnh cell **Cấu hình chạy** rồi chạy các cell từ trên xuống. Thiết lập hiện tại bật `RUN_PRETRAIN` và đọc bộ token TinyStories đã chuẩn bị.

| Mục đích | Thiết lập và đầu vào |
| --- | --- |
| Smoke test offline | Đặt `USE_TINYSTORIES=False` và `RUN_PRETRAIN=False`, giữ `FULL_PROFILE=False`. Notebook dùng dữ liệu mẫu đi kèm để kiểm tra BPE round-trip, forward/backward, causal mask, padding, overfit, save/load, resume và sinh văn bản có hoặc không có cache. |
| Tiền huấn luyện từ đầu | Đặt `USE_TINYSTORIES=True`, `RUN_PRETRAIN=True`, `RESUME_PRETRAIN=False` và chuẩn bị `data/archive/train.csv`, `data/archive/validation.csv`, mỗi tệp có cột `text`. Notebook học BPE từ `BPE_TRAIN_DOCS` truyện đầu của tập train rồi mã hóa toàn bộ hai tập vào `data/tinystories_full/`. Nếu thư mục checkpoint đã có kết quả cần giữ, chọn đường dẫn checkpoint và log khác cho lượt mới. |
| Huấn luyện tiếp | Giữ bộ token và tokenizer đã tạo, đặt `USE_TINYSTORIES=False`, `RUN_PRETRAIN=True` và `RESUME_PRETRAIN=True`. Notebook nạp `last.pt` và kiểm tra tính tương thích của dữ liệu, cấu hình mô hình, precision và thiết lập huấn luyện. Điều chỉnh `PRETRAIN_MAX_STEPS` và `PRETRAIN_EPOCHS` để mốc tổng vượt bước đã lưu. |
| Sinh từ checkpoint | Đặt `RUN_PRETRAIN=False` và `GENERATION_USE_PRETRAINED=True` để nạp `best.pt` hiện có. Phần sinh hỗ trợ greedy, sampling với temperature/top-k và dừng ở EOS. |
| Benchmark checkpoint | Bật `FULL_PROFILE` và `PROFILE_USE_PRETRAINED` để đo `best.pt` khi bật và tắt KV cache. Với `PROFILE_DEVICE='auto'`, notebook ưu tiên CUDA khi có. |

Cấu hình hiện tại giới hạn tiền huấn luyện ở **19.000 bước tối ưu hóa**, với batch size 2, tích lũy gradient qua 8 batch và chuỗi dài 512 token. Đặt `PRETRAIN_MAX_STEPS=None` để chạy đủ số epoch đã chọn. Bộ token đi cùng checkpoint báo cáo được tạo với `BPE_TRAIN_DOCS=2_000`. [Vòng lặp huấn luyện](src/training.py) · [Sinh văn bản](src/generation.py) · [KV cache](src/kv_cache.py)

## Kết quả đã ghi nhận

- Checkpoint TinyStories dùng trong báo cáo được lưu ở bước **19.000**, với validation loss **2,2968** và validation perplexity **9,94**.
- Benchmark dùng chính checkpoint này trên NVIDIA GeForce RTX 4050 Laptop GPU, FP16 và batch size 1. Với prompt 2.048 token và 128 token sinh mới, tốc độ decode tăng từ **4,60 lên 25,45 token/s (5,53×)** khi bật KV cache. Thời gian ra token đầu tăng từ **171 lên 316 ms**. Mỗi cấu hình được đo 5 lần sau một lần warm-up.

| Đầu ra cục bộ | Nội dung |
| --- | --- |
| `data/tinystories_full/` | `tokenizer.json`, `train.bin`, `validation.bin` và `corpus.json` chứa thông tin kiểm chứng dữ liệu. |
| `checkpoints/tinystories_full_100m_restart/` | `best.pt` theo validation loss và `last.pt` để huấn luyện tiếp. |
| `results/pretrain_full_100m_restart/` | `train.csv` ghi loss và perplexity, `training.png` hiển thị đường cong huấn luyện. |
| `results/profiling/` | `runs.csv`, `summary.csv`, `benchmark.json` và `benchmark.png` theo từng cấu hình đo. |
| `checkpoints/posttraining_100m/`, `results/posttraining_100m/` | Checkpoint và kết quả tinh chỉnh, đánh giá. |

Dữ liệu, checkpoint và kết quả sinh ra được lưu cục bộ theo [.gitignore](.gitignore).

## Hậu huấn luyện và demo

- [posttraining_05_08.ipynb](notebooks/posttraining_05_08.ipynb) nạp checkpoint TinyStories để thực hiện Full SFT, LoRA SFT, DPO và đánh giá đầu ra.
- [report_visualizations.ipynb](notebooks/report_visualizations.ipynb) tạo biểu đồ từ các kết quả đã lưu. [Báo cáo đồ án](Baocao.pdf)
- Chạy `.\.venv\Scripts\python.exe demo/app.py` từ thư mục gốc rồi mở `http://127.0.0.1:8000` để thử sinh văn bản và so sánh thời gian khi bật hoặc tắt KV cache. [Checkpoint cần có cho demo](demo/README.md)
