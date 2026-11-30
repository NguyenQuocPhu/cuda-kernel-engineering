"""Lab 2 · Gọi kernel CUDA tự viết từ Python (ctypes + DLL), so với PyTorch   (bài 2.2 §8)

Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
  bài 2.2, mục "8.2. Lab 2 — Gọi kernel CUDA của bạn từ Python".

Bạn viết:
    TODO 2a  (trong rmsnorm.cu) kernel RMSNorm: một block một hàng
             y_j = x_j / sqrt(mean(x^2) + eps) * w_j
    TODO 2b  (trong file này) khai báo chữ ký hàm C cho lib.rmsnorm_launch bằng ctypes
             và gọi nó với con trỏ GPU của tensor (tensor.data_ptr()).

Chạy:
  py -3.11 run.py                       (▶ Run trong lab runner tự build rmsnorm.dll trước)
"""

import ctypes
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_lib():
    name = "rmsnorm.dll" if sys.platform == "win32" else "librmsnorm.so"
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        sys.exit(f"Chua co {name}. Build truoc: nvcc -O3 -arch=native -shared -Xcompiler /utf-8 -o {name} rmsnorm.cu")
    lib = ctypes.CDLL(path)
    # TODO(2b): khai báo chữ ký cho lib.rmsnorm_launch:
    #   argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int, c_float]
    #   restype  = c_int
    #   Nếu thiếu, ctypes sẽ truyền float sai kiểu -> kết quả sai âm thầm.
    #>>>
    lib.rmsnorm_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.rmsnorm_launch.restype = ctypes.c_int
    #<<<
    return lib


def rmsnorm_mine(lib, x: torch.Tensor, w: torch.Tensor, eps=1e-6) -> torch.Tensor:
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.float32
    y = torch.empty_like(x)
    rows, d = x.shape
    err = lib.rmsnorm_launch(x.data_ptr(), w.data_ptr(), y.data_ptr(), rows, d, eps)
    if err != 0:
        raise RuntimeError(f"CUDA error {err}")
    return y


def rmsnorm_torch(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def time_gpu(fn, reps=20):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / reps


def main():
    lib = load_lib()
    torch.manual_seed(0)
    # 512 token x hidden 2048 (cỡ một model ~1B tham số)
    x = torch.randn(512, 2048, device="cuda")
    w = torch.rand(2048, device="cuda") + 0.5

    ref = rmsnorm_torch(x, w)
    got = rmsnorm_mine(lib, x, w)
    torch.cuda.synchronize()
    err = (got - ref).abs().max().item()
    ok = err < 1e-4

    t_torch = time_gpu(lambda: rmsnorm_torch(x, w))
    t_mine = time_gpu(lambda: rmsnorm_mine(lib, x, w))
    nbytes = 2 * x.numel() * 4
    print(f"max |err| = {err:.2e} -> {'OK' if ok else 'FAIL'}")
    print(f"torch (nhieu op)    : {t_torch * 1e3:7.1f} us  ({nbytes / t_torch / 1e6:6.1f} GB/s)")
    print(f"kernel cua ban      : {t_mine * 1e3:7.1f} us  ({nbytes / t_mine / 1e6:6.1f} GB/s)")
    print(f"=> {t_torch / t_mine:.2f}x")
    print("\nCau hoi: torch.rmsnorm 'ngay tho' goi bao nhieu kernel va doc/ghi bo nho bao nhieu lan?"
          "\nVi sao gop (fuse) lai thanh 1 kernel thi nhanh hon?")


if __name__ == "__main__":
    main()
