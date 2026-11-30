// Lab 2 · SGEMM — bậc thang tối ưu nhân ma trận, đo bằng % cuBLAS          (bài 2.8 §3–§6)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.8, mục "11.2. Lab 2 — SGEMM: 5 bậc thang".
//
// Bạn viết:
//     TODO 2a  k2_coalesced: như k1 nhưng threadIdx.x chạy theo CỘT
//     TODO 2b  k3 smem tiled 32x32: nạp tile A, B vào shared memory, mỗi giá trị dùng lại 32 lần
//     TODO 2c  k4 1D block tiling: block tính tile C 64x64, mỗi thread tính 8 phần tử
//              cùng cột, giá trị B nằm trong register được dùng lại 8 lần
//     TODO 2d  k5 2D block tiling (thử thách): mỗi thread tính 8x8 phần tử, outer product
//              trong register
//
// nvcc-flags: -lcublas
// Chạy:
//   .\build.ps1 -Lab lab2 -Run

#include "common.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <functional>
#include <random>

#define CUBLAS_CHECK(call)                                                            \
    do {                                                                              \
        cublasStatus_t s__ = (call);                                                  \
        if (s__ != CUBLAS_STATUS_SUCCESS) {                                           \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(s__), __FILE__, __LINE__); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

// ---------------------------------------------------------------- k1 (cho sẵn)
// x -> hàng: 32 thread trong warp đọc A ở 32 hàng khác nhau (stride K), ghi C stride N.
__global__ void k1_naive(int M, int N, int K, const float* A, const float* B, float* C)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

// ---------------------------------------------------------------- k2
// TODO(2a): giống k1 nhưng đổi vai: col lấy từ chiều x, row lấy từ chiều y.
//   Khi đó 32 thread trong warp có cùng row, col liên tiếp:
//   B[k*N + col] coalesced, A[row*K + k] là broadcast (cùng địa chỉ).
__global__ void k2_coalesced(int M, int N, int K, const float* A, const float* B, float* C)
{
    //>>>
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
    //<<<
}

// ---------------------------------------------------------------- k3
constexpr int T = 32;
// TODO(2b): shared memory tiling, block 32x32 thread, mỗi thread 1 phần tử C.
//   for (t = 0; t < K; t += 32):
//       As[ty][tx] = A[row*K + t + tx];   Bs[ty][tx] = B[(t + ty)*N + col];
//       __syncthreads();
//       for k < 32: acc += As[ty][k] * Bs[k][tx];
//       __syncthreads();
//   Mỗi phần tử A, B giờ được đọc từ DRAM 1 lần cho cả tile thay vì 32 lần.
__global__ void k3_smem(int M, int N, int K, const float* A, const float* B, float* C)
{
    //>>>
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int t = 0; t < K; t += T) {
        As[ty][tx] = A[row * K + t + tx];
        Bs[ty][tx] = B[(t + ty) * N + col];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
    //<<<
}

// ---------------------------------------------------------------- k4
constexpr int BM4 = 64, BN4 = 64, BK4 = 8, TM4 = 8;   // 512 thread / block
// TODO(2c): 1D block tiling. Block tính tile C 64x64; mỗi thread tính TM4 = 8 phần tử
//   cùng cột: hàng threadRow*8 .. threadRow*8+7, cột threadCol.
//   - threadCol = tid % BN4, threadRow = tid / BN4
//   - mỗi vòng bk: nạp As (64x8) và Bs (8x64), mỗi thread nạp đúng 1 phần tử mỗi mảng
//   - for d < BK4:  b = Bs[d][threadCol];  for r < 8: acc[r] += As[threadRow*8 + r][d] * b
//   Giá trị b nằm trong register được dùng lại 8 lần.
__global__ void k4_1d_tiling(int M, int N, int K, const float* A, const float* B, float* C)
{
    //>>>
    __shared__ float As[BM4 * BK4];
    __shared__ float Bs[BK4 * BN4];
    const int tid = threadIdx.x;
    const int threadCol = tid % BN4, threadRow = tid / BN4;
    const int innerColA = tid % BK4, innerRowA = tid / BK4;
    const int innerColB = tid % BN4, innerRowB = tid / BN4;

    A += blockIdx.y * BM4 * K;
    B += blockIdx.x * BN4;
    C += blockIdx.y * BM4 * N + blockIdx.x * BN4;

    float acc[TM4] = {0.0f};
    for (int bk = 0; bk < K; bk += BK4) {
        As[innerRowA * BK4 + innerColA] = A[innerRowA * K + innerColA];
        Bs[innerRowB * BN4 + innerColB] = B[innerRowB * N + innerColB];
        __syncthreads();
        A += BK4;
        B += BK4 * N;
#pragma unroll
        for (int d = 0; d < BK4; ++d) {
            const float b = Bs[d * BN4 + threadCol];
#pragma unroll
            for (int r = 0; r < TM4; ++r) acc[r] += As[(threadRow * TM4 + r) * BK4 + d] * b;
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < TM4; ++r) C[(threadRow * TM4 + r) * N + threadCol] = acc[r];
    //<<<
}

// ---------------------------------------------------------------- k5
constexpr int BM5 = 128, BN5 = 128, BK5 = 8, TM5 = 8, TN5 = 8;   // 256 thread / block
// TODO(2d) — thử thách: 2D block tiling. Mỗi thread tính 8x8 phần tử C.
//   - threadCol = tid % (BN5/TN5), threadRow = tid / (BN5/TN5)   (lưới 16x16 thread)
//   - nạp As (128x8 = 1024 phần tử) và Bs (8x128): 256 thread, mỗi thread nạp 4 phần tử
//     mỗi mảng (bước nhảy strideA = 256/BK5 hàng, strideB = 256/BN5 hàng)
//   - for d < BK5:  regM[i] = As[threadRow*8 + i][d];  regN[j] = Bs[d][threadCol*8 + j];
//                   acc[i][j] += regM[i] * regN[j]      (outer product 8x8)
//   16 lần đọc shared cho 64 FMA (k3: 2 lần đọc cho 1 FMA).
__global__ void k5_2d_tiling(int M, int N, int K, const float* A, const float* B, float* C)
{
    //>>>
    __shared__ float As[BM5 * BK5];
    __shared__ float Bs[BK5 * BN5];
    const int tid = threadIdx.x;
    const int threadCol = tid % (BN5 / TN5), threadRow = tid / (BN5 / TN5);
    const int innerRowA = tid / BK5, innerColA = tid % BK5, strideA = blockDim.x / BK5;
    const int innerRowB = tid / BN5, innerColB = tid % BN5, strideB = blockDim.x / BN5;

    A += blockIdx.y * BM5 * K;
    B += blockIdx.x * BN5;
    C += blockIdx.y * BM5 * N + blockIdx.x * BN5;

    float acc[TM5][TN5] = {{0.0f}};
    float regM[TM5], regN[TN5];
    for (int bk = 0; bk < K; bk += BK5) {
        for (int off = 0; off < BM5; off += strideA)
            As[(innerRowA + off) * BK5 + innerColA] = A[(innerRowA + off) * K + innerColA];
        for (int off = 0; off < BK5; off += strideB)
            Bs[(innerRowB + off) * BN5 + innerColB] = B[(innerRowB + off) * N + innerColB];
        __syncthreads();
        A += BK5;
        B += BK5 * N;
#pragma unroll
        for (int d = 0; d < BK5; ++d) {
#pragma unroll
            for (int i = 0; i < TM5; ++i) regM[i] = As[(threadRow * TM5 + i) * BK5 + d];
#pragma unroll
            for (int j = 0; j < TN5; ++j) regN[j] = Bs[d * BN5 + threadCol * TN5 + j];
#pragma unroll
            for (int i = 0; i < TM5; ++i)
#pragma unroll
                for (int j = 0; j < TN5; ++j) acc[i][j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM5; ++i)
#pragma unroll
        for (int j = 0; j < TN5; ++j) C[(threadRow * TM5 + i) * N + threadCol * TN5 + j] = acc[i][j];
    //<<<
}

// ---------------------------------------------------------------- host
int main()
{
    device_report();
    const int M = 2048, N = 2048, K = 2048;
    const size_t sa = size_t(M) * K, sb = size_t(K) * N, sc = size_t(M) * N;
    std::vector<float> hA(sa), hB(sb), ref(sc), got(sc);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto& v : hA) v = u(rng);
    for (auto& v : hB) v = u(rng);

    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, sa * 4));
    CUDA_CHECK(cudaMalloc(&B, sb * 4));
    CUDA_CHECK(cudaMalloc(&C, sc * 4));
    CUDA_CHECK(cudaMemcpy(A, hA.data(), sa * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, hB.data(), sb * 4, cudaMemcpyHostToDevice));

    // cuBLAS là column-major: C^T = B^T * A^T  <=>  C = A * B (row-major)
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    const float alpha = 1.0f, beta = 0.0f;
    auto run_cublas = [&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N); };
    run_cublas();
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(ref.data(), C, sc * 4, cudaMemcpyDeviceToHost));
    float t_cublas = bench(run_cublas, 2, 10);
    const double flops = 2.0 * M * N * K;

    struct V { const char* name; std::function<void()> launch; };
    std::vector<V> vs = {
        {"k1_naive",      [&] { k1_naive<<<dim3(M / 32, N / 32), dim3(32, 32)>>>(M, N, K, A, B, C); }},
        {"k2_coalesced",  [&] { k2_coalesced<<<dim3(N / 32, M / 32), dim3(32, 32)>>>(M, N, K, A, B, C); }},
        {"k3_smem",       [&] { k3_smem<<<dim3(N / T, M / T), dim3(T, T)>>>(M, N, K, A, B, C); }},
        {"k4_1d_tiling",  [&] { k4_1d_tiling<<<dim3(N / BN4, M / BM4), BM4 * BN4 / TM4>>>(M, N, K, A, B, C); }},
        {"k5_2d_tiling",  [&] { k5_2d_tiling<<<dim3(N / BN5, M / BM5), BM5 * BN5 / (TM5 * TN5)>>>(M, N, K, A, B, C); }},
    };

    std::printf("SGEMM %dx%dx%d\n\n%-14s %10s %10s %10s %12s %6s\n", M, N, K, "kernel", "ms", "GFLOP/s",
                "% cuBLAS", "max|err|", "check");
    for (auto& v : vs) {
        CUDA_CHECK(cudaMemset(C, 0, sc * 4));
        v.launch();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(got.data(), C, sc * 4, cudaMemcpyDeviceToHost));
        double err = 0;
        for (size_t i = 0; i < sc; ++i) err = std::max(err, double(std::fabs(got[i] - ref[i])));
        bool ok = err < 1e-2;
        float ms = bench(v.launch, 1, ok ? 5 : 1);
        std::printf("%-14s %10.2f %10.0f %9.0f%% %12.2e %6s\n", v.name, ms, gflops(flops, ms),
                    100.0 * t_cublas / ms, err, verdict(ok));
    }
    std::printf("%-14s %10.2f %10.0f %9.0f%%\n", "cuBLAS", t_cublas, gflops(flops, t_cublas), 100.0);

    std::printf("\nCau hoi: buoc nao tang nhieu nhat? Dung roofline (Lab 1) giai thich vi sao k3 van con xa cuBLAS.\n");
    CUBLAS_CHECK(cublasDestroy(h));
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
    return 0;
}
