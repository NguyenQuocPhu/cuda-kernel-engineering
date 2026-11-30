// Lab 7 · Mini-project — softmax theo hàng (kernel có trong mọi LLM)     (bài 2.3, tổng hợp)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.9. Lab 7 — Mini-project: softmax theo hàng".
//
// Bạn viết:
//     TODO 7a  block_reduce(v, is_max, shared): gộp max hoặc sum của cả block.
//     TODO 7b  softmax_block_per_row: một BLOCK lo một hàng (grid = rows); ba lượt đi
//              qua hàng: tìm max, cộng exp, ghi kết quả.
//
// Chạy:
//   .\build.ps1 -Lab lab7 -Run

#include "common.cuh"
#include <cfloat>
#include <cmath>
#include <random>

constexpr int BLOCK = 256;

__device__ __forceinline__ float warp_max(float v)
{
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float warp_sum(float v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Cho sẵn: một thread một hàng.
__global__ void softmax_thread_per_row(const float* __restrict__ x, float* __restrict__ y, int rows, int cols)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + size_t(r) * cols;
    float*       yr = y + size_t(r) * cols;
    float m = -FLT_MAX;
    for (int c = 0; c < cols; ++c) m = fmaxf(m, xr[c]);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) s += __expf(xr[c] - m);
    float inv = 1.0f / s;
    for (int c = 0; c < cols; ++c) yr[c] = __expf(xr[c] - m) * inv;
}

// Hàm phụ: reduce một giá trị trên cả block (BLOCK thread), mọi thread nhận kết quả.
//   is_max = true -> lấy max, false -> lấy tổng.
//   Dùng shared[32] để gom kết quả của từng warp.
// TODO(7a): viết block_reduce.
//   1. v = warp_max/warp_sum(v); lane 0 ghi shared[warp]
//   2. __syncthreads()
//   3. warp 0: đọc shared[lane] (lane < số warp, còn lại dùng giá trị trung tính
//      -FLT_MAX hoặc 0), reduce lần nữa, lane 0 ghi shared[0]
//   4. __syncthreads(); trả về shared[0]
//   Cẩn thận: gọi block_reduce hai lần liên tiếp dùng chung shared -> cần thêm
//   một __syncthreads() trước khi ghi shared lần thứ hai (đặt ở đầu hàm).
__device__ float block_reduce(float v, bool is_max, float* shared)
{
    //>>> placeholder: return v;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float neutral = is_max ? -FLT_MAX : 0.0f;

    __syncthreads();   // lần gọi trước đã đọc xong shared[0]
    v = is_max ? warp_max(v) : warp_sum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();

    if (warp == 0) {
        v = (lane < BLOCK / 32) ? shared[lane] : neutral;
        v = is_max ? warp_max(v) : warp_sum(v);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    return shared[0];
    //<<<
}

// TODO(7b): một BLOCK một hàng (grid = rows).
//   1. mỗi thread duyệt c = threadIdx.x; c < cols; c += blockDim.x  -> max cục bộ
//   2. m = block_reduce(local_max, true, shared)
//   3. duyệt lại, cộng __expf(x - m) -> sum cục bộ; s = block_reduce(..., false, ...)
//   4. duyệt lần ba, ghi y = __expf(x - m) / s
//   Vì sao vòng lặp "c += blockDim.x" lại coalesced?
__global__ void softmax_block_per_row(const float* __restrict__ x, float* __restrict__ y, int rows, int cols)
{
    //>>>
    __shared__ float shared[32];   // vùng nháp cho block_reduce
    const int r = blockIdx.x;
    const float* xr = x + size_t(r) * cols;
    float*       yr = y + size_t(r) * cols;

    float m = -FLT_MAX;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
    m = block_reduce(m, true, shared);

    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(xr[c] - m);
    s = block_reduce(s, false, shared);

    const float inv = 1.0f / s;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __expf(xr[c] - m) * inv;
    //<<<
}

static void softmax_cpu(const std::vector<float>& x, std::vector<float>& y, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[size_t(r) * cols];
        float*       yr = &y[size_t(r) * cols];
        double m = -FLT_MAX, s = 0.0;
        for (int c = 0; c < cols; ++c) m = std::max(m, double(xr[c]));
        for (int c = 0; c < cols; ++c) s += std::exp(double(xr[c]) - m);
        for (int c = 0; c < cols; ++c) yr[c] = float(std::exp(double(xr[c]) - m) / s);
    }
}

static double max_abs_err(const std::vector<float>& a, const std::vector<float>& b)
{
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, double(std::fabs(a[i] - b[i])));
    return e;
}

int main()
{
    DeviceInfo d = device_report();

    // Gần với attention score: 4096 hàng (token) x 2048 cột (context).
    const int    rows = 4096, cols = 2048;
    const size_t elems = size_t(rows) * cols;
    const size_t bytes = elems * sizeof(float);

    std::vector<float> hx(elems), ref(elems), got(elems);
    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    for (auto& v : hx) v = dist(rng);
    softmax_cpu(hx, ref, rows, cols);

    float *x = nullptr, *y = nullptr;
    CUDA_CHECK(cudaMalloc(&x, bytes));
    CUDA_CHECK(cudaMalloc(&y, bytes));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), bytes, cudaMemcpyHostToDevice));

    std::printf("Softmax %d x %d float (%.0f MB). Ideal traffic = read 1x + write 1x.\n\n", rows, cols, bytes / 1e6);
    std::printf("%-24s %10s %10s %8s %12s %6s\n", "kernel", "time(ms)", "GB/s", "% peak", "max |err|", "check");

    auto run = [&](const char* name, auto launch) {
        CUDA_CHECK(cudaMemset(y, 0, bytes));
        launch();
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(got.data(), y, bytes, cudaMemcpyDeviceToHost));
        double err = max_abs_err(got, ref);
        float ms = bench(launch);
        double bw = gbps(2.0 * bytes, ms);
        std::printf("%-24s %10.3f %10.1f %7.0f%% %12.2e %6s\n", name, ms, bw, 100 * bw / d.peak_gbps, err,
                    verdict(err < 1e-5));
    };

    run("softmax_thread_per_row", [&] { softmax_thread_per_row<<<div_up(rows, BLOCK), BLOCK>>>(x, y, rows, cols); });
    run("softmax_block_per_row",  [&] { softmax_block_per_row<<<rows, BLOCK>>>(x, y, rows, cols); });

    std::printf("\nThu them: (1) gop buoc 1+2 thanh 'online softmax' (max va sum trong MOT lan doc);"
                " (2) dung float4 de doc 16 byte/thread. Moi buoc do lai GB/s.\n");

    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return 0;
}
