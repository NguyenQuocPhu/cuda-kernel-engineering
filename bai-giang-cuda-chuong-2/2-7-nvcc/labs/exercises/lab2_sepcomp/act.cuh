// act.cuh — khai báo hàm kích hoạt dùng chung giữa nhiều file .cu
#pragma once

// Định nghĩa nằm trong act.cu (một translation unit KHÁC).
// main.cu gọi hàm này từ trong kernel -> cần separate compilation (-rdc=true).
__device__ float silu(float x);
__device__ float relu(float x);
