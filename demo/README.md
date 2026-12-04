# Demo sinh văn bản

Từ thư mục gốc dự án, dùng môi trường Python đã cài `requirements.txt` để chạy:

```powershell
python demo/app.py
```

Mở `http://127.0.0.1:8000` trong trình duyệt. Để chọn CPU hoặc đổi cổng, chạy `python demo/app.py --device cpu --port 8001`. Dừng bằng `Ctrl+C` trong terminal.

- **TinyStories** viết tiếp một đoạn truyện. **Full SFT** sinh câu trả lời từ một yêu cầu. Chọn mô hình rồi bấm **Dùng prompt mẫu** để thử.
- Bật hoặc tắt **KV cache** và sinh lại với cùng prompt để xem thời gian. Demo dùng greedy decoding. Thời gian hiển thị tính phần sinh token, không gồm thời gian nạp checkpoint.
- `app.py` nạp checkpoint khi mô hình được chọn lần đầu và gọi `src.generation.generate`. `index.html` chứa giao diện và mã gửi prompt.

Demo cần tokenizer `data/tinystories_full/tokenizer.json` và checkpoint nền `checkpoints/tinystories_full_100m_restart/best.pt`. Lựa chọn Full SFT cần thêm `checkpoints/posttraining_100m/full_sft_best.pt`. Đây là các tệp đầu ra mà notebook huấn luyện và hậu huấn luyện sử dụng. Demo đọc chúng tại chỗ và chạy trên loopback.
