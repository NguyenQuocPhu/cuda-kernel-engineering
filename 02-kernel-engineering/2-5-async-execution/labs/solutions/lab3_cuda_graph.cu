// Lab 3 · CUDA Graphs — xóa chi phí launch của một "decode step"        (bài 2.5 §7)
//
// Đề bài đầy đủ (bối cảnh, dữ liệu vào, ví dụ, cách chấm): trang bài giảng,
//   bài 2.5, mục "11.3. Lab 3 — CUDA Graphs cho "bước decode"".
//
// Bạn viết:
//     TODO 3a  build_graph: capture one_step(x, s) vào một graph, instantiate, trả về
//              graphExec. Mỗi bước sau đó chỉ cần cudaGraphLaunch.
//
// Chạy:
//   .\build.ps1 -Lab lab3 -Run

#include "common.cuh"

constexpr int KERNELS_PER_STEP = 300;
constexpr int STEPS = 100;
constexpr int N = 4096;   // kích thước hidden của một model nhỏ

__global__ void tiny_op(float* x, int n, float a)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * a + 1e-3f;
}

static void one_step(float* x, cudaStream_t s)
{
    for (int k = 0; k < KERNELS_PER_STEP; ++k)
        tiny_op<<<div_up(N, 256), 256, 0, s>>>(x, N, k % 2 ? 0.999f : 1.001f);
}

// TODO(3a): capture one_step(x, s) vào một graph và trả về graphExec đã instantiate.
//   cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)
//   one_step(x, s)
//   cudaStreamEndCapture(s, &graph)
//   cudaGraphInstantiate(&exec, graph, 0)
//   cudaGraphDestroy(graph)   // exec vẫn dùng được
static cudaGraphExec_t build_graph(float* x, cudaStream_t s)
{
    //>>> placeholder: return nullptr;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    one_step(x, s);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return exec;
    //<<<
}

int main()
{
    device_report();
    float *x = nullptr;
    CUDA_CHECK(cudaMalloc(&x, N * sizeof(float)));
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<float> a(N), b(N);

    // Cách 1: launch thường
    CUDA_CHECK(cudaMemsetAsync(x, 0, N * sizeof(float), s));
    one_step(x, s);   // warmup
    CUDA_CHECK(cudaMemsetAsync(x, 0, N * sizeof(float), s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    HostTimer t;
    for (int i = 0; i < STEPS; ++i) one_step(x, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    double t_plain = t.ms();
    CUDA_CHECK(cudaMemcpy(a.data(), x, N * sizeof(float), cudaMemcpyDeviceToHost));

    // Cách 2: graph
    cudaGraphExec_t exec = build_graph(x, s);
    double t_graph = 0;
    bool ok = false;
    if (!exec) {
        std::printf("FAIL: build_graph tra ve nullptr -> TODO(3a)\n");
    } else {
        CUDA_CHECK(cudaGraphLaunch(exec, s));   // warmup
        CUDA_CHECK(cudaMemsetAsync(x, 0, N * sizeof(float), s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        t.reset();
        for (int i = 0; i < STEPS; ++i) CUDA_CHECK(cudaGraphLaunch(exec, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        t_graph = t.ms();
        CUDA_CHECK(cudaMemcpy(b.data(), x, N * sizeof(float), cudaMemcpyDeviceToHost));
        ok = (a == b);
        CUDA_CHECK(cudaGraphExecDestroy(exec));
    }

    std::printf("%d buoc x %d kernel/buoc, N = %d\n\n", STEPS, KERNELS_PER_STEP, N);
    std::printf("%-16s %12s %14s %6s\n", "cach", "ms/buoc", "us/kernel", "check");
    std::printf("%-16s %12.3f %14.2f %6s\n", "launch thuong", t_plain / STEPS, 1000 * t_plain / STEPS / KERNELS_PER_STEP, "ref");
    if (exec)
        std::printf("%-16s %12.3f %14.2f %6s\n", "CUDA graph", t_graph / STEPS, 1000 * t_graph / STEPS / KERNELS_PER_STEP, verdict(ok));
    if (exec) std::printf("\nNhanh hon %.2fx. Neu day la LLM: %.0f -> %.0f token/s chi nho bot overhead.\n",
                          t_plain / t_graph, 1000.0 * STEPS / t_plain, 1000.0 * STEPS / t_graph);

    CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFree(x));
    return 0;
}
