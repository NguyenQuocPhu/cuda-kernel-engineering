// rmsnorm.cu — kernel CUDA của bạn, đóng gói thành DLL để Python gọi (Lab 2, bài 2.2)
//
// ■ ĐỀ BÀI (phần kernel — đọc đề đầy đủ trong run.py)
//   RMSNorm cho mỗi hàng x có d phần tử:
//     y_j = x_j / sqrt(mean(x^2) + eps) * w_j
//   TODO 2a: một block 256 thread lo một hàng.
//     1. Mỗi thread cộng bình phương các phần tử j = threadIdx.x, +256, +512, ...
//     2. Gộp tổng cả block (warp shuffle, rồi gộp các warp qua shared memory).
//     3. Tính inv = rsqrtf(tổng / d + eps), rồi ghi y.
//
// ■ BUILD THỦ CÔNG (lab runner tự làm)
//   nvcc -O3 -arch=native -shared -Xcompiler /utf-8 -o rmsnorm.dll rmsnorm.cu
//   Linux/WSL: nvcc -O3 -arch=native -shared -Xcompiler -fPIC -o librmsnorm.so rmsnorm.cu

#include <cuda_runtime.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Một block một hàng, blockDim.x = 256.
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int d, float eps)
{
    __shared__ float warp_sums[32];
    const float* xr = x + size_t(blockIdx.x) * d;
    float*       yr = y + size_t(blockIdx.x) * d;

    // TODO(2a): tính tổng bình phương của hàng (grid-stride theo threadIdx.x),
    //   reduce trong warp bằng __shfl_down_sync, gom qua warp_sums, để mọi thread
    //   biết inv = rsqrtf(sum / d + eps). Rồi ghi yr[j] = xr[j] * inv * w[j].
    //   (Cùng kỹ thuật với block_reduce ở bài 2.3 Lab 7.)
    //>>>
    float s = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) s += xr[j] * xr[j];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = (lane < (blockDim.x + 31) / 32) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) warp_sums[0] = s;
    }
    __syncthreads();
    const float inv = rsqrtf(warp_sums[0] / d + eps);
    for (int j = threadIdx.x; j < d; j += blockDim.x) yr[j] = xr[j] * inv * w[j];
    //<<<
}

// Hàm C mà Python gọi qua ctypes. Con trỏ là địa chỉ GPU (tensor.data_ptr()).
// Trả về mã lỗi CUDA (0 = thành công).
EXPORT int rmsnorm_launch(const float* x, const float* w, float* y, int rows, int d, float eps)
{
    rmsnorm_kernel<<<rows, 256>>>(x, w, y, d, eps);
    return (int)cudaGetLastError();
}
