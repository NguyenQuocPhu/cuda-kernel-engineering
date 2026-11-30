// act.cu — định nghĩa các hàm kích hoạt (device code ở file riêng)
#include "act.cuh"

__device__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ float relu(float x) { return x > 0.0f ? x : 0.0f; }
