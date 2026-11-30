// Lab 3 · Reduction (tính tổng) — bậc thang tối ưu từ ~1 GB/s tới gần peak  (bài 2.3 §4, §9)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.5. Lab 3 — Reduction: bậc thang tối ưu (§4, §8)".
//
// Bạn viết:
//     TODO 3a  r2: cây trong shared memory, chỉ số XEN KẼ (tid % (2*s) == 0)
//     TODO 3b  r3: cây trong shared memory, địa chỉ TUẦN TỰ (tid < s)
//     TODO 3c  r4: grid-stride loop + warp shuffle + MỘT atomicAdd mỗi block
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "common.cuh"

constexpr int BLOCK = 256;

// r0 — cho sẵn. 16 triệu atomic vào CÙNG một địa chỉ: bị tuần tự hóa.
__global__ void r0_atomic_each(const float* __restrict__ x, size_t n, float* out)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

// r1 — cho sẵn (bài giảng §4.2 + §8.4): mỗi block 1 atomic.
//   Nhưng thread 0 cộng 256 số tuần tự trong khi 255 thread ngồi chờ.
__global__ void r1_block_serial(const float* __restrict__ x, size_t n, float* out)
{
    __shared__ float s[BLOCK];
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    s[threadIdx.x] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int k = 0; k < BLOCK; ++k) sum += s[k];
        atomicAdd(out, sum);
    }
}

// TODO(3a): reduction dạng cây, chỉ số XEN KẼ.
//   for (s = 1; s < blockDim.x; s *= 2):
//       if (tid % (2*s) == 0) sdata[tid] += sdata[tid + s];
//       __syncthreads();
//   Cuối cùng thread 0 atomicAdd(out, sdata[0]).
//   Hỏi: ở vòng s=1, trong một warp có bao nhiêu lane làm việc?
__global__ void r2_tree_interleaved(const float* __restrict__ x, size_t n, float* out)
{
    //>>>
    __shared__ float s[BLOCK];
    unsigned tid = threadIdx.x;
    size_t i = size_t(blockIdx.x) * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();

    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
    //<<<
}

// TODO(3b): reduction dạng cây, địa chỉ TUẦN TỰ.
//   for (s = blockDim.x/2; s > 0; s >>= 1):
//       if (tid < s) sdata[tid] += sdata[tid + s];
//       __syncthreads();
//   Các lane làm việc luôn dồn về đầu -> cả warp cùng nhánh -> hết divergence,
//   và truy cập shared stride 1 -> không bank conflict.
__global__ void r3_tree_sequential(const float* __restrict__ x, size_t n, float* out)
{
    //>>>
    __shared__ float s[BLOCK];
    unsigned tid = threadIdx.x;
    size_t i = size_t(blockIdx.x) * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();

    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
    //<<<
}

// Cộng 32 giá trị trong một warp bằng shuffle, không cần shared memory.
__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// TODO(3c): bản "production".
//   1. Grid-stride loop: mỗi thread tự cộng NHIỀU phần tử vào biến register
//        for (i = global_id; i < n; i += gridDim.x * blockDim.x) sum += x[i];
//   2. sum = warp_sum(sum);  lane 0 của mỗi warp ghi vào shared[warp_id]
//   3. __syncthreads();  warp 0 đọc shared (BLOCK/32 giá trị), warp_sum lần nữa
//   4. thread 0 atomicAdd(out, ...)  -> chỉ (số block) atomic
//   Grid nhỏ: vài block mỗi SM là đủ (host đã tính sẵn).
__global__ void r4_warp_shuffle(const float* __restrict__ x, size_t n, float* out)
{
    //>>>
    __shared__ float warp_partial[BLOCK / 32];
    float sum = 0.0f;
    size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) sum += x[i];

    sum = warp_sum(sum);
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) warp_partial[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        sum = (lane < BLOCK / 32) ? warp_partial[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) atomicAdd(out, sum);
    }
    //<<<
}

int main()
{
    DeviceInfo d = device_report();

    const size_t n     = (size_t(1) << 24) - 37;     // lẻ, không chia hết BLOCK
    const size_t bytes = n * sizeof(float);

    std::vector<float> h(n, 1.0f);
    float *x = nullptr, *out = nullptr;
    CUDA_CHECK(cudaMalloc(&x, bytes));
    CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x, h.data(), bytes, cudaMemcpyHostToDevice));

    const unsigned grid_full  = div_up(n, BLOCK);
    const unsigned grid_small = d.sm_count * (d.max_threads_per_sm / BLOCK) * 2;

    struct Variant {
        const char* name;
        void (*kernel)(const float*, size_t, float*);
        unsigned grid;
    };
    Variant variants[] = {
        {"r0_atomic_each",      r0_atomic_each,      grid_full},
        {"r1_block_serial",     r1_block_serial,     grid_full},
        {"r2_tree_interleaved", r2_tree_interleaved, grid_full},
        {"r3_tree_sequential",  r3_tree_sequential,  grid_full},
        {"r4_warp_shuffle",     r4_warp_shuffle,     grid_small},
    };

    std::printf("N = %zu float (%.0f MB), expected sum = %zu\n\n", n, bytes / 1e6, n);
    std::printf("%-22s %8s %10s %10s %8s %14s %6s\n", "kernel", "grid", "time(ms)", "GB/s", "% peak", "sum", "check");

    for (const Variant& v : variants) {
        float result = 0.0f;
        CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));
        v.kernel<<<v.grid, BLOCK>>>(x, n, out);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(&result, out, sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = (result == float(n));

        float ms = bench([&] {
            cudaMemsetAsync(out, 0, sizeof(float));
            v.kernel<<<v.grid, BLOCK>>>(x, n, out);
        });
        double bw = gbps(double(bytes), ms);
        std::printf("%-22s %8u %10.3f %10.1f %7.0f%% %14.0f %6s\n", v.name, v.grid, ms, bw,
                    100.0 * bw / d.peak_gbps, result, verdict(ok));
    }

    std::printf("\nThu them: doi BLOCK = 128/512, doi grid_small x1/x4/x8. Ghi lai dieu ban thay.\n");

    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(out));
    return 0;
}
