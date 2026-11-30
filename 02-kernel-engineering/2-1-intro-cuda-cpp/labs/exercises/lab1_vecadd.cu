// Lab 1 · vecAdd từ đầu đến cuối — GPU có thật sự nhanh hơn?        (bài 2.1 §4–§6)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.1, mục "Lab 1 — vecAdd từ đầu đến cuối".
//
// Bạn viết:
//     TODO 1a  kernel vecAdd: mỗi thread lo một chỉ số i, có bounds check (i < n)
//     TODO 1b  num_blocks(n, threads): số block cần launch, làm tròn LÊN
//     TODO 1c  cudaMalloc dA, dB, dC rồi cudaMemcpy hA, hB lên GPU
//     TODO 1d  cudaMemcpy dC về hC, rồi cudaFree cả ba
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run        (hoặc nút ▶ Run trong lab runner)

#include "common.cuh"

// TODO(1a): C[i] = A[i] + B[i] với i là global index; nhớ bounds check.
__global__ void vecAdd(const float* A, const float* B, float* C, int n)
{
    // TODO: viết code ở đây
}

// TODO(1b): số block để phủ hết n phần tử với `threads` thread mỗi block.
static int num_blocks(int n, int threads)
{
    // TODO: viết code ở đây
    return 1;   // xóa dòng này khi đã viết xong
}

int main()
{
    device_report();

    const int    n     = (1 << 24) + 11;          // cố ý không chia hết 256
    const size_t bytes = size_t(n) * sizeof(float);
    const int    threads = 256;

    std::vector<float> hA(n), hB(n), hC(n, 0.0f), ref(n);
    for (int i = 0; i < n; ++i) { hA[i] = float(i % 100); hB[i] = 0.5f * float(i % 7); }

    // Mốc CPU
    HostTimer tc;
    for (int i = 0; i < n; ++i) ref[i] = hA[i] + hB[i];
    double cpu_ms = tc.ms();

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    double t_alloc = 0, t_h2d = 0, t_d2h = 0;
    float  t_kernel = 0;

    // TODO(1c): cấp phát dA, dB, dC trên GPU (cudaMalloc), copy hA, hB lên.
    //   Bọc mọi lệnh bằng CUDA_CHECK(...). Đo bằng HostTimer:
    //     HostTimer t;  ...  t_alloc = t.ms();
    //   cudaMemcpy là đồng bộ (blocking), nên đo bằng đồng hồ CPU là được.
    // TODO: viết code ở đây

    if (dA && dB && dC) {
        const int blocks = num_blocks(n, threads);
        t_kernel = bench([&] { vecAdd<<<blocks, threads>>>(dA, dB, dC, n); });
    } else {
        std::printf("FAIL: dA/dB/dC chua duoc cap phat -> TODO(1c)\n");
    }

    // TODO(1d): copy dC về hC (đo t_d2h), rồi cudaFree cả ba buffer.
    // TODO: viết code ở đây

    bool ok = true;
    for (int i = 0; i < n; ++i)
        if (hC[i] != ref[i]) { ok = false; std::printf("Sai tai i=%d: %f != %f\n", i, hC[i], ref[i]); break; }

    const double gpu_total = t_h2d + t_kernel + t_d2h;
    std::printf("n = %d float (%.0f MB moi mang)\n\n", n, bytes / 1e6);
    std::printf("%-22s %10s\n", "chang", "ms");
    std::printf("%-22s %10.2f\n", "cudaMalloc x3", t_alloc);
    std::printf("%-22s %10.2f   (%.1f GB/s qua PCIe)\n", "H2D copy (A, B)", t_h2d, gbps(2.0 * bytes, float(t_h2d)));
    std::printf("%-22s %10.2f   (%.1f GB/s VRAM)\n", "kernel vecAdd", t_kernel, gbps(3.0 * bytes, t_kernel));
    std::printf("%-22s %10.2f\n", "D2H copy (C)", t_d2h);
    std::printf("%-22s %10.2f\n", "GPU tong (khong alloc)", gpu_total);
    std::printf("%-22s %10.2f\n", "CPU vong for", cpu_ms);
    std::printf("\nket qua: %s\n", verdict(ok));
    std::printf("\nCau hoi: kernel nhanh hon CPU bao nhieu lan? Tinh ca copy thi sao?"
                " Vay khi nao dua viec len GPU moi co loi?\n");
    return ok ? 0 : 1;
}
