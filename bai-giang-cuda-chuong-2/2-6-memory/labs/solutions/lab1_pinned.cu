// Lab 1 · Pageable vs pinned — băng thông PCIe thật của máy bạn           (bài 2.6 §2)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.6, mục "12.1. Lab 1 — Pageable vs pinned: băng thông PCIe thật".
//
// Bạn viết:
//     TODO 1a  alloc_pinned(bytes): cấp phát host memory pinned, trả về con trỏ
//     TODO 1b  free_pinned(p): giải phóng vùng nhớ đó
//
// Chạy:
//   .\build.ps1 -Lab lab1 -Run

#include "common.cuh"

// TODO(1a): cấp phát `bytes` byte host memory pinned, trả về con trỏ.
static float* alloc_pinned(size_t bytes)
{
    //>>> placeholder: return nullptr;
    float* p = nullptr;
    CUDA_CHECK(cudaMallocHost(&p, bytes));
    return p;
    //<<<
}

// TODO(1b): giải phóng vùng nhớ cấp bởi alloc_pinned.
static void free_pinned(float* p)
{
    //>>>
    CUDA_CHECK(cudaFreeHost(p));
    //<<<
}

int main()
{
    device_report();
    const size_t max_bytes = size_t(256) << 20;
    std::vector<float> pageable(max_bytes / sizeof(float), 1.0f);
    float* pinned = alloc_pinned(max_bytes);
    if (!pinned) { std::printf("FAIL: alloc_pinned tra ve nullptr -> TODO(1a)\n"); return 1; }
    std::fill(pinned, pinned + max_bytes / sizeof(float), 1.0f);

    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, max_bytes));

    std::printf("%10s | %12s %12s | %12s %12s\n", "size", "H2D page", "H2D pinned", "D2H page", "D2H pinned");
    for (size_t mb : {1, 4, 16, 64, 256}) {
        size_t b = mb << 20;
        float h2d_pg = bench([&] { CUDA_CHECK(cudaMemcpy(d, pageable.data(), b, cudaMemcpyHostToDevice)); }, 1, 5);
        float h2d_pn = bench([&] { CUDA_CHECK(cudaMemcpy(d, pinned, b, cudaMemcpyHostToDevice)); }, 1, 5);
        float d2h_pg = bench([&] { CUDA_CHECK(cudaMemcpy(pageable.data(), d, b, cudaMemcpyDeviceToHost)); }, 1, 5);
        float d2h_pn = bench([&] { CUDA_CHECK(cudaMemcpy(pinned, d, b, cudaMemcpyDeviceToHost)); }, 1, 5);
        std::printf("%7zu MB | %9.1f GB/s %7.1f GB/s | %9.1f GB/s %7.1f GB/s\n", mb, gbps(b, h2d_pg),
                    gbps(b, h2d_pn), gbps(b, d2h_pg), gbps(b, d2h_pn));
    }

    // Chi phí cấp phát pinned — lý do không nên pin mọi thứ
    HostTimer t;
    float* tmp = alloc_pinned(max_bytes);
    double alloc_ms = t.ms();
    free_pinned(tmp);
    std::printf("\ncudaMallocHost 256 MB mat %.1f ms (malloc thuong gan nhu 0)\n", alloc_ms);
    std::printf("Cau hoi: so voi VRAM (Lab 0 bai 2.3) PCIe cham hon bao nhieu lan?"
                " Dieu do noi gi ve viec load weight model len GPU?\n");

    free_pinned(pinned);
    CUDA_CHECK(cudaFree(d));
    return 0;
}
