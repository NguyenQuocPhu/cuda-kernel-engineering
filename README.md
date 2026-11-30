# CUDA Kernel Engineering

*A hands-on course in GPU & CPU kernel engineering, from SIMT basics to quantized LLM inference.*

Tài liệu tự học CUDA theo hướng "học xong dùng được": viết kernel GPU và CPU, chạy LLM quantize nhanh.

| Thư mục | Nội dung |
|---|---|
| [`01-cuda-platform/`](01-cuda-platform/) | Chương 1: nền tảng CUDA |
| [`02-kernel-engineering/`](02-kernel-engineering/) | Chương 2–3: kernel SIMT, bộ nhớ, matmul/roofline, kernel CPU, quantization, lab runner và project mini-LLM |

Bắt đầu: đọc [`02-kernel-engineering/README.md`](02-kernel-engineering/README.md). Muốn làm lab ngay trong trang bài giảng:

```powershell
cd 02-kernel-engineering
node tools/serve.js      # rồi mở http://127.0.0.1:4173/
```

Model cho project mini-LLM không nằm trong repo; tải bằng `project-minillm/get_model.ps1`.
