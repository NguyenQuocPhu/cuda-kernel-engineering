// Lab 2 · Grid 2D với dim3 — hình dạng block có quan trọng không?    (bài 2.1 §7)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.1, mục "Lab 2 — Grid 2D và hình dạng block".
//
// Bạn viết:
//     TODO 2a  kernel matAdd: tính (r, c) từ blockIdx/threadIdx, kiểm tra CẢ HAI biên
//     TODO 2b  make_grid(block, rows, cols): grid đủ phủ cols theo x và rows theo y
//
// Chạy:
//   .\build.ps1 -Lab lab2 -Run

#include "common.cuh"

// TODO(2a): C[r][c] = A[r][c] + B[r][c]
//   c = blockIdx.x * blockDim.x + threadIdx.x   (cột — chiều x)
//   r = blockIdx.y * blockDim.y + threadIdx.y   (hàng — chiều y)
//   chỉ số phẳng = r * cols + c; nhớ kiểm tra cả r < rows và c < cols.
__global__ void matAdd(const float* A, const float* B, float* C, int rows, int cols)
{
    //>>>
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        size_t i = size_t(r) * cols + c;
        C[i] = A[i] + B[i];
    }
    //<<<
}

// TODO(2b): grid đủ phủ cols theo x và rows theo y.
static dim3 make_grid(dim3 block, int rows, int cols)
{
    //>>> placeholder: return dim3(1, 1);
    return dim3((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    //<<<
}

int main()
{
    DeviceInfo d = device_report();

    const int rows = 3000, cols = 5000;            // không chia hết cho 32
    const size_t elems = size_t(rows) * cols, bytes = elems * sizeof(float);

    std::vector<float> hA(elems), hB(elems), hC(elems);
    for (size_t i = 0; i < elems; ++i) { hA[i] = float(i % 13); hB[i] = float(i % 29); }

    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, bytes));
    CUDA_CHECK(cudaMalloc(&B, bytes));
    CUDA_CHECK(cudaMalloc(&C, bytes));
    CUDA_CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 shapes[] = {dim3(256, 1), dim3(32, 8), dim3(16, 16), dim3(8, 32), dim3(1, 256)};

    std::printf("Ma tran %d x %d\n\n%-10s %-12s %10s %10s %8s %6s\n", rows, cols, "block", "grid", "time(ms)",
                "GB/s", "% peak", "check");
    for (dim3 blk : shapes) {
        dim3 grid = make_grid(blk, rows, cols);
        CUDA_CHECK(cudaMemset(C, 0, bytes));
        matAdd<<<grid, blk>>>(A, B, C, rows, cols);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < elems && ok; ++i) ok = (hC[i] == hA[i] + hB[i]);

        float ms = bench([&] { matAdd<<<grid, blk>>>(A, B, C, rows, cols); });
        double bw = gbps(3.0 * bytes, ms);
        char bs[16], gs[24];
        std::snprintf(bs, sizeof bs, "%ux%u", blk.x, blk.y);
        std::snprintf(gs, sizeof gs, "%ux%u", grid.x, grid.y);
        std::printf("%-10s %-12s %10.3f %10.1f %7.0f%% %6s\n", bs, gs, ms, bw, 100 * bw / d.peak_gbps, verdict(ok));
    }

    std::printf("\nCau hoi: vi sao 1x256 cham nhu vay du so thread bang nhau?\n");
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
    return 0;
}
