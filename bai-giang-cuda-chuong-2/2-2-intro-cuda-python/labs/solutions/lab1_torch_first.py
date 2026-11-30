"""Lab 1 · "Dùng thư viện trước" — PyTorch trên GPU và cách bấm giờ cho đúng  (bài 2.2 §2)

Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
  bài 2.2, mục "8.1. Lab 1 — Thư viện trước: PyTorch trên GPU, bấm giờ cho đúng".

Bạn viết:
    TODO 1a  time_gpu(fn): warmup 2 lần, rồi đo bằng torch.cuda.Event, trả về trung vị (ms)
    TODO 1b  chuyển mảng NumPy lên GPU
    TODO 1c  đưa tensor GPU về NumPy

Chạy:
  py -3.11 lab1_torch_first.py          (hoặc ▶ Run trong lab runner)
"""

import time

import numpy as np
import torch


def time_gpu(fn, reps=10):
    """Trả về thời gian trung vị (ms) của fn() chạy trên GPU."""
    # TODO(1a): warmup 2 lần; mỗi lần đo: start = torch.cuda.Event(enable_timing=True),
    #   end = ...; start.record(); fn(); end.record(); end.synchronize();
    #   t = start.elapsed_time(end). Trả về trung vị.
    #>>> placeholder: return 0.0
    for _ in range(2):
        fn()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.median(times))
    #<<<


def time_cpu(fn, reps=5):
    fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1e3)
    return float(np.median(times))


def to_gpu(a: np.ndarray) -> torch.Tensor:
    # TODO(1b): chuyển mảng NumPy lên GPU (torch.from_numpy(...).to("cuda")).
    #>>> placeholder: return torch.from_numpy(a)
    return torch.from_numpy(a).to("cuda")
    #<<<


def to_cpu(t: torch.Tensor) -> np.ndarray:
    # TODO(1c): đưa tensor về CPU dưới dạng NumPy (.cpu().numpy()).
    #>>> placeholder: return np.zeros(1, dtype=np.float32)
    return t.cpu().numpy()
    #<<<


def main():
    assert torch.cuda.is_available(), "Can PyTorch ban CUDA"
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    print("-" * 62)

    # Cách bấm giờ SAI: không đồng bộ
    x = torch.randn(4096, 4096, device="cuda")
    y = x @ x                      # warmup: khởi tạo cuBLAS
    torch.cuda.synchronize()
    t = time.perf_counter()
    y = x @ x
    wrong = (time.perf_counter() - t) * 1e3
    torch.cuda.synchronize()
    t = time.perf_counter()
    y = x @ x
    torch.cuda.synchronize()
    right = (time.perf_counter() - t) * 1e3
    print(f"[sai ] perf_counter quanh x @ x, KHONG synchronize: {wrong:8.3f} ms")
    print(f"[dung] perf_counter + torch.cuda.synchronize()    : {right:8.3f} ms\n")

    rng = np.random.default_rng(0)
    cases = {
        "cong vector 16M": (rng.random(1 << 24, dtype=np.float32), rng.random(1 << 24, dtype=np.float32),
                            np.add, torch.add, 1.0 * (1 << 24)),
        "matmul 2048x2048": (rng.random((2048, 2048), dtype=np.float32), rng.random((2048, 2048), dtype=np.float32),
                             np.matmul, torch.matmul, 2.0 * 2048 ** 3),
    }

    print(f"{'phep toan':18} {'NumPy CPU':>11} {'GPU tinh':>10} {'GPU+copy':>10} {'GFLOP/s GPU':>12} {'check':>6}")
    for name, (a, b, np_op, t_op, flops) in cases.items():
        t_cpu = time_cpu(lambda: np_op(a, b))
        ga, gb = to_gpu(a), to_gpu(b)
        ok = ga.is_cuda and gb.is_cuda
        t_gpu = time_gpu(lambda: t_op(ga, gb)) if ok else 0.0
        t_all = time_cpu(lambda: to_cpu(t_op(to_gpu(a), to_gpu(b))))
        ref = np_op(a, b)
        got = to_cpu(t_op(ga, gb)) if ok else np.zeros(1)
        ok = ok and got.shape == ref.shape and np.allclose(got, ref, rtol=1e-3, atol=1e-2)
        gfl = flops / (t_gpu * 1e-3) / 1e9 if t_gpu > 0 else 0
        print(f"{name:18} {t_cpu:9.2f}ms {t_gpu:8.2f}ms {t_all:8.2f}ms {gfl:12.0f} {'OK' if ok else 'FAIL':>6}")

    print("\nCau hoi: vi sao matmul dang dua len GPU ke ca khi phai copy, con cong vector thi khong?"
          "\n(Goi y: so phep tinh tren moi byte phai chuyen — 'arithmetic intensity', bai 2.8.)")


if __name__ == "__main__":
    main()
