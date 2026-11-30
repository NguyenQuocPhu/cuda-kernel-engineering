// Lab 1 · Cờ biên dịch thay đổi tốc độ VÀ độ chính xác như thế nào         (bài 2.7 §4–§5)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.7, mục "10.1. Lab 1 — Cờ biên dịch đổi tốc độ và độ chính xác".
//
// Bạn viết:
//     TODO 1a  hàm gelu (dùng tanhf; sqrt(2/pi) = 0.7978845608f)
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run
//   .\build.ps1 -Lab lab1 -Flags "-use_fast_math" -Out fast -Run
//   .\build.ps1 -Lab lab1 -Flags "-G" -Out debug -Run
//   .\build.ps1 -Lab lab1 -Flags "--resource-usage" -Out res

#include "common.cuh"
#include <cmath>

// TODO(1a): GELU xấp xỉ tanh, dùng tanhf. Hằng số sqrt(2/pi) = 0.7978845608f.
__device__ __forceinline__ float gelu(float x)
{
    //>>> placeholder: return x;
    const float k = 0.7978845608f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
    //<<<
}

__global__ void gelu_kernel(const float* __restrict__ in, float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu(in[i]);
}

// Hỏi GPU xem kernel được biên dịch ở chế độ nào.
//   -G định nghĩa __CUDACC_DEBUG__ trong pass device.
//   -use_fast_math bật -ftz=true: số denormal (như 1e-40f) bị "flush" về 0.
__global__ void probe_mode(int* mode, float tiny)
{
#if defined(__CUDACC_DEBUG__)
    *mode = 2;
#else
    *mode = (tiny * 1.5f == 0.0f) ? 1 : 0;
#endif
}

static double gelu_ref(double x)
{
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

int main()
{
    DeviceInfo d = device_report();
    const int n = 1 << 24;
    std::vector<float> h(n), out(n);
    for (int i = 0; i < n; ++i) h[i] = -8.0f + 16.0f * float(i) / float(n);   // quét [-8, 8)

    float *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(din, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const unsigned grid = div_up(n, 256);
    float ms = bench([&] { gelu_kernel<<<grid, 256>>>(din, dout, n); });
    CUDA_CHECK(cudaMemcpy(out.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));

    double max_abs = 0, max_rel = 0;
    for (int i = 0; i < n; ++i) {
        double r = gelu_ref(h[i]);
        double e = std::fabs(out[i] - r);
        max_abs = std::max(max_abs, e);
        if (std::fabs(r) > 1e-3) max_rel = std::max(max_rel, e / std::fabs(r));
    }

    int* dmode;
    int hmode = -1;
    CUDA_CHECK(cudaMalloc(&dmode, sizeof(int)));
    probe_mode<<<1, 1>>>(dmode, 1e-40f);
    CUDA_CHECK(cudaMemcpy(&hmode, dmode, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dmode));
    const char* names[] = {"mac dinh -O3", "-use_fast_math", "-G (debug)"};
    std::printf("che do     : %s\n", hmode >= 0 && hmode <= 2 ? names[hmode] : "?");
    std::printf("kernel     : %.3f ms  (%.1f GB/s, %.0f%% peak)\n", ms, gbps(2.0 * n * sizeof(float), ms),
                100 * gbps(2.0 * n * sizeof(float), ms) / d.peak_gbps);
    std::printf("max |err|  : %.3e\n", max_abs);
    std::printf("max rel err: %.3e   %s\n", max_rel, verdict(max_abs < 1e-2));
    std::printf("\nCau hoi: kernel nay memory-bound hay compute-bound? Dieu do giai thich"
                " vi sao -use_fast_math giup it/nhieu the nao?\n");

    CUDA_CHECK(cudaFree(din));
    CUDA_CHECK(cudaFree(dout));
    return 0;
}
