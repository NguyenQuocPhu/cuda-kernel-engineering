// Lab 2 · Matrix transpose — global -> shared -> padding -> nhiều việc/thread  (bài 2.3 §7)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.3, mục "11.4. Lab 2 — Transpose: global → shared → padding (§7)".
//
// Bạn viết:
//     TODO 2a  transpose_smem: tile[32][32]. Đọc một ô 32x32 của a (coalesced) vào tile,
//              __syncthreads(), rồi ghi ô đó ra c ở block "đối xứng" (blockIdx.x và
//              blockIdx.y đổi vai) sao cho lúc ghi, thread liên tiếp ghi ô liên tiếp.
//     TODO 2b  transpose_smem_pad: giống 2a, chỉ đổi tile thành [32][33] để phá
//              bank conflict khi đọc tile theo cột.
//     TODO 2c  transpose_smem_pad_4x: block 32x8 thay vì 32x32; mỗi thread lo 4 hàng
//              của ô (hàng ty, ty+8, ty+16, ty+24) bằng vòng for j += 8.
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run
//   Nsight: ncu --section MemoryWorkloadAnalysis_Tables -k regex:transpose bin\exercises\lab2_transpose.exe

#include "common.cuh"

constexpr int TILE = 32;

#define INDX(row, col, ld) (((row) * (ld)) + (col))

// Trần: copy 2D, đọc và ghi đều coalesced.
__global__ void copy_2d(int m, const float* __restrict__ a, float* __restrict__ c)
{
    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    if (row < m && col < m) c[INDX(row, col, m)] = a[INDX(row, col, m)];
}

// v1 — bản global memory trong bài giảng (đã cho sẵn).
__global__ void transpose_naive(int m, const float* __restrict__ a, float* __restrict__ c)
{
    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    if (row < m && col < m) c[INDX(col, row, m)] = a[INDX(row, col, m)];
}

// TODO(2a): transpose qua shared memory, tile[32][32].
//   1. Đọc a -> tile[threadIdx.y][threadIdx.x]   (coalesced)
//   2. __syncthreads()
//   3. Ghi tile[threadIdx.x][threadIdx.y] -> c ở block "đối xứng"
//      hàng ra = blockIdx.x*TILE + threadIdx.y, cột ra = blockIdx.y*TILE + threadIdx.x
//   Chú ý: __syncthreads() phải nằm NGOÀI mọi if.
__global__ void transpose_smem(int m, const float* __restrict__ a, float* __restrict__ c)
{
    // TODO: viết code ở đây
    __shared__ float tile[32][32];
    int x = TILE * blockIdx.x + threadIdx.x;
    int y = TILE * blockIdx.y + threadIdx.y;
    
    if (x < m && y < m) tile[threadIdx.y][threadIdx.x] = a[INDX(y, x, m)];
    __syncthreads();
    //c[INDX(x, y, m)] = tile[threadIdx.y][threadIdx.x];
    int new_x = TILE * blockIdx.x + threadIdx.y;
    int new_y = TILE * blockIdx.y + threadIdx.x;
    if (new_x < m && new_y < m) c[INDX(new_x, new_y, m)] = tile[threadIdx.x][threadIdx.y];
    __syncthreads();
    
}

// TODO(2b): giống 2a nhưng tile[32][33] để phá bank conflict khi đọc theo cột.
//   Chỉ khác đúng một con số. Đo xem nó đáng giá bao nhiêu.
__global__ void transpose_smem_pad(int m, const float* __restrict__ a, float* __restrict__ c)
{
    // TODO: viết code ở đây
    __shared__ float tile[32][33];
    int x = TILE * blockIdx.x + threadIdx.x;
    int y = TILE * blockIdx.y + threadIdx.y;
    
    if (x < m && y < m) tile[threadIdx.y][threadIdx.x] = a[INDX(y, x, m)];
    __syncthreads();
    //c[INDX(x, y, m)] = tile[threadIdx.y][threadIdx.x];
    int new_x = TILE * blockIdx.x + threadIdx.y;
    int new_y = TILE * blockIdx.y + threadIdx.x;
    if (new_x < m && new_y < m) c[INDX(new_x, new_y, m)] = tile[threadIdx.x][threadIdx.y];
    __syncthreads();
}

// TODO(2c) — nâng cao: block 32x8 thay vì 32x32, mỗi thread xử lý 4 phần tử
//   (vòng for j = 0; j < TILE; j += ROWS). Ít thread hơn, mỗi thread làm nhiều
//   việc hơn -> giảm chi phí index/sync, thường nhanh hơn 2b.
constexpr int ROWS = 8;
__global__ void transpose_smem_pad_4x(int m, const float* __restrict__ a, float* __restrict__ c)
{
    // TODO: viết code ở đây
    __shared__ float tile[32][33];
    int x = TILE * blockIdx.x + threadIdx.x;
    int y = TILE * blockIdx.y + threadIdx.y;
    
    if (x < m && y < m){
        for (int j = 0; j < TILE; j += ROWS){
             tile[threadIdx.y + j][threadIdx.x] = a[INDX(y + j, x, m)];
        }
    }
    __syncthreads();
    int new_x = TILE * blockIdx.x + threadIdx.y;
    int new_y = TILE * blockIdx.y + threadIdx.x;
    if (new_x < m && new_y < m){
         for (int j = 0; j < TILE; j += ROWS) c[INDX(new_x + j, new_y, m)] = tile[threadIdx.x][threadIdx.y + j];
    }
    __syncthreads();
}

static bool check_transpose(const std::vector<float>& a, const std::vector<float>& c, int m)
{
    for (int r = 0; r < m; ++r)
        for (int col = 0; col < m; ++col)
            if (c[size_t(col) * m + r] != a[size_t(r) * m + col]) return false;
    return true;
}
static void print_matrix(const std::vector<float>& a, int m)
{
    for (int r = 0; r < m; ++r) {
        for (int col = 0; col < m; ++col) {
            std::printf("%8.1f ", a[size_t(r) * m + col]);
        }
        std::printf("\n");
    }
}
static bool check_copy(const std::vector<float>& a, const std::vector<float>& c)
{
    return a == c;
}

int main()
{
    DeviceInfo d = device_report();

    // 4000 không chia hết 32 -> buộc bạn xử lý biên đúng.
    const int    m     = 4000;
    const size_t elems = size_t(m) * m;
    const size_t bytes = elems * sizeof(float);

    std::vector<float> h(elems);
    for (size_t i = 0; i < elems; ++i) h[i] = float(i % 9973);

    float *a = nullptr, *c = nullptr;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&c, bytes));
    CUDA_CHECK(cudaMemcpy(a, h.data(), bytes, cudaMemcpyHostToDevice));
    std::vector<float> back(elems);

    dim3 grid(div_up(m, TILE), div_up(m, TILE));
    dim3 block32(TILE, TILE);
    dim3 block8(TILE, ROWS);

    struct Variant {
        const char* name;
        void (*kernel)(int, const float*, float*);
        dim3 block;
        bool is_copy;
    };
    Variant variants[] = {
        {"copy_2d (ceiling)",      copy_2d,               block32, true},
        {"transpose_naive",        transpose_naive,       block32, false},
        {"transpose_smem",         transpose_smem,        block32, false},
        {"transpose_smem_pad",     transpose_smem_pad,    block32, false},
        {"transpose_smem_pad_4x",  transpose_smem_pad_4x, block8,  false},
    };

    std::printf("Matrix %d x %d float (%.0f MB)\n\n", m, m, bytes / 1e6);
    std::printf("%-24s %10s %10s %10s %10s %6s\n", "kernel", "time(ms)", "GB/s", "% peak", "% copy", "check");

    double copy_bw = 0;
    for (const Variant& v : variants) {
        CUDA_CHECK(cudaMemset(c, 0, bytes));
        v.kernel<<<grid, v.block>>>(m, a, c);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(back.data(), c, bytes, cudaMemcpyDeviceToHost));
        bool ok = v.is_copy ? check_copy(h, back) : check_transpose(h, back, m);
           //const int PRINT_SIZE = 8;

            //std::printf("\nMatrix A (first %d x %d):\n", PRINT_SIZE, PRINT_SIZE);
            //print_matrix(h, PRINT_SIZE);

            //std::printf("\nMatrix B (first %d x %d):\n", PRINT_SIZE, PRINT_SIZE);
            //print_matrix(back, PRINT_SIZE);
        float ms  = bench([&] { v.kernel<<<grid, v.block>>>(m, a, c); });
        double bw = gbps(2.0 * bytes, ms);
        if (v.is_copy) copy_bw = bw;
        std::printf("%-24s %10.3f %10.1f %9.0f%% %9.0f%% %6s\n", v.name, ms, bw,
                    100.0 * bw / d.peak_gbps, 100.0 * bw / copy_bw, verdict(ok));
    }

    std::printf("\nBuoc tiep: chay Nsight Compute de thay so sector/request va bank conflict (xem README).\n");

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(c));
    return 0;
}
