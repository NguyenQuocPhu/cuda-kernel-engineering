// Lab 2 · Unified Memory trên máy của bạn — mô hình nào, cái giá ẩn ở đâu  (bài 2.6 §5)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.6, mục "12.2. Lab 2 — Unified Memory: mô hình nào, cái giá ẩn ở đâu".
//
// Bạn viết:
//     TODO 2a  đọc 3 attribute của device (pageableMemoryAccess, concurrentManagedAccess,
//              hostNativeAtomicSupported), rồi xác định mô hình UM theo cây quyết định §5.2.
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run

#include "common.cuh"
#include <string>

__global__ void touch(float* x, size_t n)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 1.0001f + 1.0f;
}

struct UmInfo {
    int pageable, concurrent, host_atomic;
    std::string model;
};

// TODO(2a): đọc các attribute bằng cudaDeviceGetAttribute(&v, attr, dev):
//   cudaDevAttrPageableMemoryAccess, cudaDevAttrConcurrentManagedAccess,
//   cudaDevAttrHostNativeAtomicSupported
// rồi đặt info.model theo §5.2:
//   pageable && host_atomic  -> "Full UM (ATS, hardware coherence)"
//   pageable                 -> "Full UM (HMM, software coherence)"
//   concurrent               -> "Full UM (chi managed memory)"
//   con lai                  -> "Limited UM"
static UmInfo query_um(int dev)
{
    UmInfo info{};
    //>>> placeholder: info.model = "?";
    CUDA_CHECK(cudaDeviceGetAttribute(&info.pageable, cudaDevAttrPageableMemoryAccess, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&info.concurrent, cudaDevAttrConcurrentManagedAccess, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&info.host_atomic, cudaDevAttrHostNativeAtomicSupported, dev));
    if (info.pageable && info.host_atomic) info.model = "Full UM (ATS, hardware coherence)";
    else if (info.pageable)                info.model = "Full UM (HMM, software coherence)";
    else if (info.concurrent)              info.model = "Full UM (chi managed memory)";
    else                                   info.model = "Limited UM";
    //<<<
    return info;
}

static float time_kernel(float* x, size_t n)
{
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    touch<<<div_up(n, 256), 256>>>(x, n);
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaGetLastError());
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

int main()
{
    device_report();
    UmInfo um = query_um(0);
    std::printf("pageableMemoryAccess=%d concurrentManagedAccess=%d hostNativeAtomic=%d\n", um.pageable,
                um.concurrent, um.host_atomic);
    std::printf("=> Mo hinh: %s\n\n", um.model.c_str());

    const size_t n = size_t(64) << 20, bytes = n * sizeof(float);   // 256 MB

    // 1. Tường minh
    std::vector<float> h(n, 1.0f);
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, bytes));
    HostTimer t;
    CUDA_CHECK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    double copy_ms = t.ms();
    time_kernel(d, n);
    float k_explicit = time_kernel(d, n);
    CUDA_CHECK(cudaFree(d));

    // 2–4. Managed
    float* m = nullptr;
    CUDA_CHECK(cudaMallocManaged(&m, bytes));
    for (size_t i = 0; i < n; ++i) m[i] = 1.0f;          // CPU ghi -> trang nằm ở host
    float k_first  = time_kernel(m, n);
    float k_second = time_kernel(m, n);
    m[0] += 1.0f;                                          // CPU chạm 1 phần tử
    float k_after_touch = time_kernel(m, n);

    std::printf("%-44s %10s\n", "kich ban", "ms");
    std::printf("%-44s %10.2f\n", "1. cudaMemcpy H2D 256 MB (tuong minh)", copy_ms);
    std::printf("%-44s %10.2f\n", "   kernel tren cudaMalloc", k_explicit);
    std::printf("%-44s %10.2f\n", "2. managed: kernel lan 1 (sau khi CPU ghi)", k_first);
    std::printf("%-44s %10.2f\n", "3. managed: kernel lan 2", k_second);
    std::printf("%-44s %10.2f\n", "4. managed: CPU cham 1 phan tu -> kernel", k_after_touch);

    if (um.concurrent) {
        for (size_t i = 0; i < n; ++i) m[i] = 1.0f;
        cudaMemLocation loc{};
        loc.type = cudaMemLocationTypeDevice;
        loc.id = 0;
        CUDA_CHECK(cudaMemPrefetchAsync(m, bytes, loc, 0, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::printf("%-44s %10.2f\n", "5. managed + cudaMemPrefetchAsync -> kernel", time_kernel(m, n));
    } else {
        std::printf("\n(May nay khong ho tro prefetch: concurrentManagedAccess = 0)\n");
    }

    std::printf("\nCau hoi: (1) kich ban 2 cham hon (1. copy + kernel) bao nhieu lan, vi sao?"
                " (2) kich ban 4 co cham nhu kich ban 2 khong? Driver di chuyen ca mang hay chi"
                " mot trang?\n");
    CUDA_CHECK(cudaFree(m));
    return um.model == "?" ? 1 : 0;
}
