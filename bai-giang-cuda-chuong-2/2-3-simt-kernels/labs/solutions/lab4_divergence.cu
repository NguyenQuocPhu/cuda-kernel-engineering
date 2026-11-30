// Lab 4 · Warp divergence — cùng lượng việc, khác cách rẽ nhánh         (bài 2.3 §2.1)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.6. Lab 4 — Warp divergence (§2)".
//
// Bạn viết:
//     TODO 4a  branch_by_warp: vẫn đúng một nửa số thread chạy work_a, nhưng chọn sao cho
//              cả 32 lane của một warp luôn đi CÙNG một nhánh.
//
// Chạy:
//   .\build.ps1 -Lab lab4 -Run

#include "common.cuh"

constexpr int ITERS = 512;

// Hai khối tính toán nặng (compute-bound) để thời gian rẽ nhánh lộ rõ.
__device__ __forceinline__ float work_a(float v)
{
    for (int k = 0; k < ITERS; ++k) v = __sinf(v) * 1.0001f + 0.5f;
    return v;
}
__device__ __forceinline__ float work_b(float v)
{
    for (int k = 0; k < ITERS; ++k) v = __cosf(v) * 0.9999f + 0.25f;
    return v;
}

// Cho sẵn: rẽ nhánh theo lane chẵn/lẻ -> MỌI warp đều bị divergence.
__global__ void branch_by_lane(float* data, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = data[i];
    if (threadIdx.x % 2 == 0) v = work_a(v);
    else                      v = work_b(v);
    data[i] = v;
}

// TODO(4a): cùng điều kiện "một nửa số thread chạy work_a", nhưng chọn sao cho
//   cả 32 lane của một warp luôn đi CÙNG một nhánh.
//   Gợi ý: điều kiện dựa trên chỉ số warp (threadIdx.x / 32), không phải lane.
__global__ void branch_by_warp(float* data, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = data[i];
    //>>>
    if ((threadIdx.x / 32) % 2 == 0) v = work_a(v);
    else                             v = work_b(v);
    //<<<
    data[i] = v;
}

// Mốc so sánh: không rẽ nhánh, mọi thread chạy work_a.
__global__ void no_branch(float* data, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    data[i] = work_a(data[i]);
}

int main()
{
    device_report();

    const int n = 1 << 22;
    float* data = nullptr;
    CUDA_CHECK(cudaMalloc(&data, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(data, 0, n * sizeof(float)));

    const int block = 256;
    const unsigned grid = div_up(n, block);

    float t_none = bench([&] { no_branch<<<grid, block>>>(data, n); });
    float t_lane = bench([&] { branch_by_lane<<<grid, block>>>(data, n); });
    float t_warp = bench([&] { branch_by_warp<<<grid, block>>>(data, n); });

    std::printf("%-18s %10s %10s\n", "kernel", "time(ms)", "x no_branch");
    std::printf("%-18s %10.3f %10.2f\n", "no_branch",      t_none, 1.0);
    std::printf("%-18s %10.3f %10.2f\n", "branch_by_lane", t_lane, t_lane / t_none);
    std::printf("%-18s %10.3f %10.2f\n", "branch_by_warp", t_warp, t_warp / t_none);

    // Nếu TODO chưa làm, branch_by_warp không gọi work_* nên chạy rất nhanh.
    if (t_warp < 0.5f * t_none)
        std::printf("\nFAIL: branch_by_warp nhanh bat thuong -> TODO(4a) chua lam?\n");

    std::printf("\nCau hoi: branch_by_warp co cham hon no_branch khong? Vi sao?\n");
    CUDA_CHECK(cudaFree(data));
    return 0;
}
