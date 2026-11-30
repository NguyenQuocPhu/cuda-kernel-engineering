// cpu_common.h — tiện ích cho các lab CPU (bài 3.x)
//
// - Timer + bench_cpu(): đo bằng std::chrono, warmup rồi lấy median
// - aligned_vec<T>: vector căn 64 byte (cache line, hợp AVX2/AVX-512)
// - cpu_report(): in số core/thread và tập lệnh SIMD có sẵn
//
// Không cần sửa file này.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <omp.h>

#ifdef _MSC_VER
#include <intrin.h>
#include <malloc.h>
#else
#include <cpuid.h>
#endif

struct Timer {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    }
};

template <class F>
double bench_cpu(F fn, int warmup = 1, int reps = 7)
{
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ms(reps);
    for (int i = 0; i < reps; ++i) {
        Timer t;
        fn();
        ms[i] = t.ms();
    }
    std::sort(ms.begin(), ms.end());
    return ms[reps / 2];
}

inline double gbps(double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; }
inline double gflops(double flops, double ms) { return flops / (ms * 1e-3) / 1e9; }
inline const char* verdict(bool ok) { return ok ? "OK  " : "FAIL"; }

// ---- bộ nhớ căn chỉnh 64 byte -------------------------------------------
struct AlignedFree {
    void operator()(void* p) const {
#ifdef _MSC_VER
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

template <class T>
struct aligned_vec {
    std::unique_ptr<T[], AlignedFree> ptr;
    size_t n = 0;
    explicit aligned_vec(size_t count) : n(count) {
        size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
#ifdef _MSC_VER
        void* p = _aligned_malloc(bytes, 64);
#else
        void* p = std::aligned_alloc(64, bytes);
#endif
        if (!p) { std::fprintf(stderr, "out of memory\n"); std::exit(1); }
        std::memset(p, 0, bytes);
        ptr.reset(static_cast<T*>(p));
    }
    T* data() { return ptr.get(); }
    const T* data() const { return ptr.get(); }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    size_t size() const { return n; }
};

// ---- thông tin CPU ------------------------------------------------------
inline void cpuid(int out[4], int leaf, int sub = 0)
{
#ifdef _MSC_VER
    __cpuidex(out, leaf, sub);
#else
    __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
}

inline void cpu_report()
{
    int r[4];
    char brand[49] = {};
    for (int i = 0; i < 3; ++i) {
        cpuid(r, 0x80000002 + i);
        std::memcpy(brand + 16 * i, r, 16);
    }
    cpuid(r, 1);
    bool fma = (r[2] >> 12) & 1;
    cpuid(r, 7, 0);
    bool avx2 = (r[1] >> 5) & 1, avx512f = (r[1] >> 16) & 1;
    bool vnni = (r[2] >> 11) & 1;

    std::printf("CPU       : %s\n", brand);
    std::printf("Threads   : %d (OpenMP max)\n", omp_get_max_threads());
    std::printf("SIMD      : AVX2=%d FMA=%d AVX-512F=%d AVX512-VNNI=%d\n", avx2, fma, avx512f, vnni);
    std::printf("--------------------------------------------------------------\n");
}
