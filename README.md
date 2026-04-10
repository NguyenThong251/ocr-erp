# ERP OCR Service — Hướng dẫn ngắn

Service **FastAPI** gọi [PaddleOCR (PyPI)](https://pypi.org/project/paddleocr/) để OCR PDF/ảnh, trả JSON cho tích hợp ERP.

Giả sử bạn đứng ở thư mục **cha** của `erp_ocr_service` (ví dụ `E:\OCR` có `erp_ocr_service\app.py`).

---

## Cài đặt

1. **Tạo và bật venv**

   ```bash
   python -m venv venv
   source venv/Scripts/activate    # Windows CMD: venv\Scripts\activate.bat
   pip install -U pip setuptools wheel
   ```

2. **Cài PaddlePaddle** (chọn một dòng)

   - GPU CUDA 12.6:  
     `pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/`
   - GPU CUDA 11.8:  
     `pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/`
   - CPU:  
     `pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/`

3. **Cài service + PaddleOCR**

   ```bash
   pip install -r erp_ocr_service/requirements-service.txt
   ```

---

## Chạy

```bash
set PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True          # Windows CMD
# export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True     # Linux / Git Bash

uvicorn erp_ocr_service.app:app --host 127.0.0.1 --port 8765
```

- Trang web: http://127.0.0.1:8765/
- Kiểm tra: http://127.0.0.1:8765/health

*(Tùy chọn: `set OCR_DEVICE=cpu` hoặc `gpu:0` — ép thiết bị.)*

Lần đầu chạy OCR cần **mạng** để tải model; sau đó cache tại `%USERPROFILE%\.paddlex\` (Windows).

---

## API

| Đường dẫn | Mô tả |
|-----------|--------|
| `POST /api/ocr` | Form: `file` (PDF/ảnh), `document_type` (tùy), `lang` (mặc định `en`). Tối đa ~40 MB/file (demo). |
| `GET /health` | Trạng thái service. |

Ví dụ:

```bash
curl -X POST http://127.0.0.1:8765/api/ocr -F "file=@your.pdf" -F "lang=en"
```

Response gồm: `summary` (số trang, dòng, độ tin cậy), `pages[].lines` (`text`, `score`, `box`), `full_text`, `erp_context.hints` (gợi ý demo).

---

## Sự cố nhanh

- **GPU không chạy:** `nvidia-smi`; cài đúng `paddlepaddle-gpu` và CUDA. Thử `OCR_DEVICE=cpu`.
- **Lỗi tải model:** kiểm tra firewall; hoặc chạy một lần `paddleocr ocr -i sample.pdf` để tải trước.
- **Hết VRAM:** dùng CPU hoặc file nhỏ hơn.

Chi tiết framework: https://www.paddlepaddle.org.cn/install/quick
