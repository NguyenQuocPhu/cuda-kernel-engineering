# Capstone — Serve a small LLM on one RTX

Đây là phần thực chiến của **CUDA Studio · C1**. Học kèm trong Studio:
`../studio/index.html#capstone`.

Mục tiêu không phải “chạy được demo”, mà là:

1. Đo được **TTFT, TPOT, throughput, p95, VRAM**.
2. Biết **prefill vs decode** đang là bottleneck gì.
3. Tối ưu có kiểm chứng, không tối ưu mù.
4. Serve một endpoint streaming, có health/metrics, và biết giới hạn của một GPU.

> Một GPU — một worker. Đừng chạy `uvicorn --workers 4` trên một GPU; mỗi worker sẽ load thêm một model và tranh VRAM.

---

## 1. Chọn model theo VRAM

| Model | FP16 weights (xấp xỉ) | Gợi ý GPU | Ghi chú |
|---|---:|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | ~1 GB | 8 GB | Baseline rẻ, dễ chạy |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | ~2.2 GB | 8 GB | Mở, nhẹ |
| `Qwen/Qwen2.5-1.5B-Instruct` | ~3 GB | 12 GB | Chất lượng khá hơn |
| `Qwen/Qwen2.5-3B-Instruct` | ~6 GB | 12 GB+ | Cần dè VRAM/KV cache |
| 7B (4-bit) | ~3.5–4.5 GB | 12 GB+ | Chất lượng/độ ổn định tùy quant |

Bắt đầu bằng **0.5B hoặc 1.1B**. Chỉ tăng model khi baseline đã ổn định và bạn có số đo.

> RTX 50 series (sm_120) cần bản PyTorch/CUDA hỗ trợ kiến trúc này. Kiểm tra `torch.cuda.get_device_capability()` trước khi chạy; nếu chưa có wheel tương thích, dùng RTX 30/40 hoặc cloud A100/H100 để học lab.

---

## 2. Cài đặt

Khuyến nghị Linux hoặc WSL2. Windows bản native cũng chạy được nhưng Nsight/WSL tiện hơn.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Cài PyTorch đúng CUDA của driver (ví dụ CUDA 12.4):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Nếu dùng 4-bit:

```bash
pip install bitsandbytes
```

Kiểm tra:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

---

## 3. Baseline

```bash
python baseline.py --model Qwen/Qwen2.5-0.5B-Instruct --runs 3
```

Ghi lại:

| Lần | TTFT (ms) | TPOT (ms) | tokens/s | VRAM (MB) |
|---|---:|---:|---:|---:|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| median | | | | |

Metric:

- **TTFT**: từ lúc gửi prompt đến token đầu tiên. Chịu ảnh hưởng bởi queue + prefill.
- **TPOT**: thời gian trung bình mỗi token sau token đầu. Chịu ảnh hưởng bởi decode/memory.
- **tokens/s**: số token sinh / tổng thời gian.
- **VRAM peak**: bộ nhớ đỉnh trong lúc chạy.

> Dự đoán trước khi chạy: TTFT hay TPOT lớn hơn? VRAM bao nhiêu? GPU utilization lúc decode cao hay thấp?

---

## 4. Profile

```bash
python profile.py --model Qwen/Qwen2.5-0.5B-Instruct --trace trace.json
```

Mở `trace.json` bằng `chrome://tracing` hoặc <https://ui.perfetto.dev/>.

Ghi lại 5 kernel chiếm nhiều CUDA time nhất. Phân loại sơ bộ:

- GEMM/attention lớn → thường thuộc **prefill**.
- Kernel nhỏ, copy KV cache, elementwise → thường thuộc **decode**.

Nsight Systems (nếu có):

```bash
nsys profile -t cuda,nvtx,osrt -o report python baseline.py --model Qwen/Qwen2.5-0.5B-Instruct
```

---

## 5. Optimization ladder

Làm **từng bước một**, đo lại sau mỗi bước. Đừng đổi ba thứ cùng lúc rồi suy đoán.

| Bước | Thử gì | Kỳ vọng | Đo gì |
|---|---|---|---|
| 0 | Baseline FP16 | — | TTFT/TPOT/VRAM |
| 1 | KV cache + attention tốt (`use_cache`, SDPA) | Giảm recompute | TPOT |
| 2 | `torch.compile` | Giảm launch/Python overhead | TPOT, thời gian warmup |
| 3 | CUDA graphs (`mode="reduce-overhead"`) | Giảm overhead decode | TPOT, VRAM |
| 4 | Batching/continuous batching | Tăng throughput tổng | tokens/s, p95 |
| 5 | 4-bit/8-bit | Giảm VRAM, có thể tăng throughput | VRAM, TTFT/TPOT, chất lượng |
| 6 | vLLM/TensorRT-LLM | Serving tối ưu hơn | p95, throughput, độ phức tạp |

Gợi ý `torch.compile`:

```python
model = torch.compile(model, mode="reduce-overhead")
```

- Lần chạy đầu sẽ chậm (compile/warmup). Đo sau warmup.
- Nếu hình dạng input thay đổi liên tục, compile có thể ít lợi; đo lại.

4-bit:

```bash
python baseline.py --model Qwen/Qwen2.5-1.5B-Instruct --load-in-4bit
```

4-bit không tự động nhanh hơn. Nó chủ yếu giúp **vừa VRAM**; dequantization và kernel có thể làm chậm.

vLLM (tùy chọn):

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype half --max-model-len 4096
```

Kiểm tra model/GPU có được hỗ trợ trước; không phải mọi quant/kernel chạy trên mọi RTX.

---

## 6. Serving

```bash
python serve.py --model Qwen/Qwen2.5-0.5B-Instruct
```

Mở:

```bash
curl -N "http://127.0.0.1:8000/generate?prompt=Xin%20ch%C3%A0o&max_new_tokens=64"
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
```

Load test:

```bash
python load_test.py --concurrency 1 --requests 10
python load_test.py --concurrency 4 --requests 20
python load_test.py --concurrency 8 --requests 20
```

Ghi lại:

| Concurrency | TTFT p95 | total p95 | tokens/s | lỗi | VRAM |
|---:|---:|---:|---:|---:|---:|
| 1 | | | | | |
| 4 | | | | | |
| 8 | | | | | |

Điểm quan trọng:

- `serve.py` cố ý dùng **một lock** để tuần tự hóa generate trên một GPU. Đây là baseline dễ hiểu, không phải serving tối ưu.
- `--workers > 1` sẽ tạo nhiều process, mỗi process load model → tranh VRAM. Chỉ dùng nhiều worker khi có nhiều GPU.
- Streaming cải thiện cảm giác chờ, không tự tăng throughput.
- Khi p95 tệ, giảm concurrency/context hoặc batching thông minh hơn; đừng chỉ thêm worker.

---

## 7. Docker

```bash
docker build -t cuda-studio-capstone .
docker run --gpus all --rm -p 8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  cuda-studio-capstone
```

Image dùng PyTorch CUDA runtime; cần NVIDIA Container Toolkit trên host.

---

## 8. Checklist production

- [ ] Một GPU → một process/worker; queue có giới hạn.
- [ ] Warmup trước khi nhận traffic.
- [ ] Giới hạn `max_new_tokens`, context, concurrency.
- [ ] Health check + metric TTFT/TPOT/p95/VRAM/lỗi.
- [ ] Timeout và hủy request khi client ngắt.
- [ ] Log có request ID; không log nội dung nhạy cảm.
- [ ] Model cache/volume; không tải lại mỗi lần restart.
- [ ] Kiểm tra nhiệt/throttle trên RTX.
- [ ] Đo chi phí điện/thời gian; one GPU có giới hạn thật.
- [ ] Không public endpoint khi chưa có auth/rate limit.

---

## 9. Deliverable

Một báo cáo ngắn gồm:

1. Bảng baseline (3 lần + median).
2. 5 kernel chính từ profiler và prefill/decode.
3. Bảng tối ưu trước/sau (ít nhất 3 bước).
4. Kết quả load test ở 1/4/8 concurrency.
5. Memo: 3 quyết định, 3 rủi ro, 3 việc tiếp theo, 1 điều chưa chắc.

## 10. Đọc thêm

- PyTorch Profiler — <https://pytorch.org/docs/stable/profiler.html>
- Nsight Systems — <https://docs.nvidia.com/nsight-systems/>
- Hugging Face `generate` — <https://huggingface.co/docs/transformers/main_classes/text_generation>
- KV cache — <https://huggingface.co/docs/transformers/kv_cache>
- `torch.compile` — <https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>
- vLLM — <https://docs.vllm.ai/>
- TensorRT-LLM — <https://nvidia.github.io/TensorRT-LLM/>
- bitsandbytes — <https://huggingface.co/docs/bitsandbytes>
- FastAPI StreamingResponse — <https://fastapi.tiangolo.com/advanced/custom-response/>
- Triton — <https://triton-lang.org/>
