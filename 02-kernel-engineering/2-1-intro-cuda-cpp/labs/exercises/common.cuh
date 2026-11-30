// common.cuh — tiện ích dùng chung cho các lab bài 2.3
//
// - CUDA_CHECK: bắt lỗi API ngay tại dòng gọi
// - bench():    đo thời gian kernel bằng CUDA Events, lấy median
// - device_report(): in thông tin GPU + băng thông đỉnh lý thuyết
//
// Không cần sửa file này.
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n  %s\n",              \
                         cudaGetErrorName(err__), __FILE__, __LINE__,           \
                         cudaGetErrorString(err__));                            \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// Kiểm tra lỗi launch (cấu hình sai) và lỗi lúc chạy kernel.
#define CUDA_CHECK_KERNEL()                                                     \
    do {                                                                        \
        CUDA_CHECK(cudaGetLastError());                                         \
        CUDA_CHECK(cudaDeviceSynchronize());                                    \
    } while (0)

struct DeviceInfo {
    char   name[256];
    int    cc_major, cc_minor;
    int    sm_count;
    int    max_threads_per_sm;
    int    max_blocks_per_sm;
    int    smem_per_sm;       // byte
    int    regs_per_sm;
    double peak_gbps;         // băng thông DRAM đỉnh lý thuyết (GB/s)
};

inline DeviceInfo device_info(int dev = 0)
{
    DeviceInfo d{};
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    std::snprintf(d.name, sizeof(d.name), "%s", p.name);
    d.cc_major           = p.major;
    d.cc_minor           = p.minor;
    d.sm_count           = p.multiProcessorCount;
    d.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
    d.max_blocks_per_sm  = p.maxBlocksPerMultiProcessor;
    d.smem_per_sm        = (int)p.sharedMemPerMultiprocessor;
    d.regs_per_sm        = p.regsPerMultiprocessor;

    int mem_clock_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    // DDR: 2 lần truyền mỗi chu kỳ. kHz * 1e3 * 2 * (bit/8) / 1e9 = GB/s
    d.peak_gbps = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
    return d;
}

inline DeviceInfo device_report(int dev = 0)
{
    DeviceInfo d = device_info(dev);
    std::printf("GPU       : %s (CC %d.%d, %d SM)\n", d.name, d.cc_major, d.cc_minor, d.sm_count);
    std::printf("Peak DRAM : %.1f GB/s (theoretical)\n", d.peak_gbps);
    std::printf("--------------------------------------------------------------\n");
    return d;
}

// Đo một lambda chứa lệnh launch kernel. Chạy warmup trước, rồi lấy median.
template <class F>
float bench(F launch, int warmup = 2, int reps = 15)
{
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK_KERNEL();

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> ms(reps);
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&ms[i], start, stop));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(ms.begin(), ms.end());
    return ms[reps / 2];
}

// bytes / ms -> GB/s
inline double gbps(double bytes, float ms) { return bytes / (ms * 1e-3) / 1e9; }

inline const char* verdict(bool ok) { return ok ? "OK  " : "FAIL"; }

inline unsigned int div_up(size_t a, size_t b) { return (unsigned int)((a + b - 1) / b); }

// Đồng hồ phía CPU (dùng cho phần đo copy/overhead ở host).
#include <chrono>
struct HostTimer {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    }
    void reset() { t0 = std::chrono::high_resolution_clock::now(); }
};

// GFLOP/s từ số phép tính và thời gian (ms).
inline double gflops(double flops, float ms) { return flops / (ms * 1e-3) / 1e9; }
