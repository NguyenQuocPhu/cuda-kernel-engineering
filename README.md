# CUDA Kernel Engineering

*A hands-on course in GPU & CPU kernel engineering, from SIMT basics to quantized LLM inference.*

Tài liệu tự học CUDA theo hướng "học xong dùng được": viết kernel GPU và CPU, chạy LLM quantize nhanh.

| Thư mục | Nội dung |
|---|---|
| [`bai-giang-cuda-platform/`](bai-giang-cuda-platform/) | Chương 1: nền tảng CUDA |
| [`bai-giang-cuda-chuong-2/`](bai-giang-cuda-chuong-2/) | Chương 2–3: kernel SIMT, bộ nhớ, matmul/roofline, kernel CPU, quantization, lab runner và project mini-LLM |

Bắt đầu: đọc [`bai-giang-cuda-chuong-2/README.md`](bai-giang-cuda-chuong-2/README.md). Muốn làm lab ngay trong trang bài giảng:

```powershell
cd bai-giang-cuda-chuong-2
node tools/serve.js      # rồi mở http://127.0.0.1:4173/
```

Model cho project mini-LLM không nằm trong repo; tải bằng `project-minillm/get_model.ps1`.
