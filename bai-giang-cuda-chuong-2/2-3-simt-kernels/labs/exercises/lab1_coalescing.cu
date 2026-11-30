// Lab 1 · Coalescing — cái giá của truy cập "nhảy cóc"                 (bài 2.3 §6)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.3. Lab 1 — Cái giá của truy cập "nhảy cóc" (§6)".
//
// Bạn viết:
//     TODO 1a  copy_strided(in, out, n, stride)
//     TODO 1b  copy_offset(in, out, n, offset)
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "common.cuh"

// TODO(1a): mỗi thread copy đúng MỘT phần tử ở vị trí i * stride.
//   - i là global index của thread (nhớ ép kiểu size_t trước khi nhân,
//     nếu không int sẽ tràn khi n lớn)
//   - nhớ bounds check với n
__global__ void copy_strided(const float* __restrict__ in, float* __restrict__ out,
                             size_t n, int stride)
{
    // TODO: viết code ở đây
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index < n){
        out[index*stride] = in[index*stride];
    }
}

// TODO(1b): mỗi thread copy phần tử ở vị trí i + offset (i là global index).
//   Bounds check với n.
__global__ void copy_offset(const float* __restrict__ in, float* __restrict__ out,
                            size_t n, int offset)
{
    // TODO: viết code ở đây
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i<n){
        out[i + offset] = in[i + offset];
    }
}

// Kiểm tra: các vị trí được copy phải bằng input, vị trí khác phải còn 0.
static bool check_strided(const std::vector<float>& out, size_t n, int stride, size_t count)
{
    for (size_t k = 0; k < count; ++k) {
        size_t i = k * stride;
        if (i >= n) break;
        if (out[i] != float(i % 1000)) return false;
        if (stride > 1 && i + 1 < n && out[i + 1] != 0.0f) return false;
    }
    return true;
}

int main()
{
    DeviceInfo d = device_report();

    const size_t n     = size_t(1) << 26;            // 64M float
    const size_t bytes = n * sizeof(float);
    const int    block = 256;

    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = float(i % 1000);

    float *in = nullptr, *out = nullptr;
    CUDA_CHECK(cudaMalloc(&in, bytes));
    CUDA_CHECK(cudaMalloc(&out, bytes + 64 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(in, h.data(), bytes, cudaMemcpyHostToDevice));

    std::vector<float> back(n);

    std::printf("[A] copy_strided: moi thread copy 1 phan tu, cach nhau 'stride'\n");
    std::printf("%8s %10s %14s %10s %6s\n", "stride", "time(ms)", "useful GB/s", "% peak", "check");
    const int strides[] = {1, 2, 4, 8, 16, 32};
    for (int s : strides) {
        // Giữ số thread cố định = n/32 để mọi stride có cùng lượng việc hữu ích
        // và không chạy ra ngoài mảng.
        const size_t threads = n / 32;
        const unsigned grid  = div_up(threads, block);

        CUDA_CHECK(cudaMemset(out, 0, bytes));
        copy_strided<<<grid, block>>>(in, out, n, s);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(back.data(), out, bytes, cudaMemcpyDeviceToHost));
        bool ok = check_strided(back, n, s, threads);

        float ms = bench([&] { copy_strided<<<grid, block>>>(in, out, n, s); });
        double useful = gbps(2.0 * threads * sizeof(float), ms);
        std::printf("%8d %10.3f %14.1f %9.0f%% %6s\n", s, ms, useful, 100.0 * useful / d.peak_gbps, verdict(ok));
    }

    std::printf("\n[B] copy_offset: lech can chinh 'offset' phan tu\n");
    std::printf("%8s %10s %14s %10s %6s\n", "offset", "time(ms)", "useful GB/s", "% peak", "check");
    const int offsets[] = {0, 1, 2, 4, 8, 16, 32};
    for (int off : offsets) {
        const size_t threads = n - 64;
        const unsigned grid  = div_up(threads, block);

        CUDA_CHECK(cudaMemset(out, 0, bytes));
        copy_offset<<<grid, block>>>(in, out, n, off);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(back.data(), out, bytes, cudaMemcpyDeviceToHost));
        bool ok = back[off] == h[off] && back[n / 2] == h[n / 2] && (off == 0 || back[off - 1] == 0.0f);

        float ms = bench([&] { copy_offset<<<grid, block>>>(in, out, n, off); });
        double useful = gbps(2.0 * threads * sizeof(float), ms);
        std::printf("%8d %10.3f %14.1f %9.0f%% %6s\n", off, ms, useful, 100.0 * useful / d.peak_gbps, verdict(ok));
    }

    std::printf("\nCau hoi: vi sao stride 8 (32 byte) gan nhu la 'day' cua do thi?"
                " Vi sao offset gan nhu khong anh huong tren GPU hien dai?\n");

    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
    return 0;
}
