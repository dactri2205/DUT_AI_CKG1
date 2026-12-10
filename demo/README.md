# Demo sinh văn bản

Từ thư mục gốc dự án, dùng môi trường Python đã cài `requirements.txt` để chạy:

```powershell
python demo/app.py
```

Mở `http://127.0.0.1:8000` trong trình duyệt. Để chọn CPU hoặc đổi cổng, chạy `python demo/app.py --device cpu --port 8001`. Dừng bằng `Ctrl+C` trong terminal.

- **TinyStories** viết tiếp một đoạn truyện. **Full SFT**, **LoRA SFT** và **DPO** trả lời yêu cầu. Chọn mô hình rồi bấm **Dùng prompt mẫu** để thử.
- **Số token mới tối đa** dùng phần ngữ cảnh còn lại sau khi mã hóa prompt, tính cả token bắt đầu và mẫu định dạng cho các mô hình hậu huấn luyện. Checkpoint TinyStories hiện có cửa sổ 2.176 token. Demo dùng cửa sổ 512 token cho Full SFT, LoRA SFT và DPO theo thiết lập hậu huấn luyện. Mô hình có thể kết thúc sớm hơn số token bạn nhập.
- Để thử prompt dài, mở [prompt-2048.txt](prompt-2048.txt), sao chép toàn bộ nội dung vào **Prompt**, chọn **TinyStories** và đặt **Số token mới tối đa** là **128**. Prompt mẫu chiếm 2.048 token, tính cả token bắt đầu.
- Bật hoặc tắt **KV cache** và sinh lại với cùng prompt để xem thời gian. Demo dùng greedy decoding. Thời gian hiển thị tính phần sinh token, không gồm thời gian nạp checkpoint.
- `app.py` nạp checkpoint khi cần, giữ tối đa hai mô hình đã nạp và gọi `src.generation.generate`. `index.html` chứa giao diện và mã gửi prompt.

Demo cần tokenizer `data/tinystories_full/tokenizer.json` và checkpoint nền `checkpoints/tinystories_full_100m_restart/best.pt`. Các lựa chọn hậu huấn luyện đọc checkpoint trong `checkpoints/posttraining_100m/`.

| Mô hình | Tệp cần thêm |
| --- | --- |
| Full SFT | `full_sft_best.pt` |
| LoRA SFT | `lora_sft_best.pt` |
| DPO | `dpo_best.pt` và `lora_sft_best.pt` để xác minh checkpoint tham chiếu |

Demo đọc các tệp tại chỗ và chạy trên loopback.
