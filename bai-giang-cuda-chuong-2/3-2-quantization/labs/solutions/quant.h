// quant.h — quantize theo khối (block quantization), dùng chung cho Lab 1–3 (bài 3.2)
//
// ■ BỐI CẢNH
//   Ý tưởng giống Q8_0 / Q4_0 của llama.cpp (ggml):
//     - chia mỗi hàng thành các khối QK = 32 phần tử
//     - mỗi khối có MỘT hệ số scale d (ggml lưu fp16; ở đây lưu float cho dễ đọc)
//     - giá trị gốc ≈ d * q, với q là số nguyên nhỏ
//   BlockQ8: q ∈ [-127, 127], 1 byte/phần tử           -> 36 byte / 32 phần tử = 9 bit/phần tử
//   BlockQ4: q ∈ [-8, 7], 4 bit/phần tử, 2 phần tử/byte -> 20 byte / 32 phần tử = 5 bit/phần tử
//   (ggml dùng scale fp16 nên Q8_0 = 8.5 bit, Q4_0 = 4.5 bit)
//   Bố cục Q4 giống ggml: qs[j] chứa q[j] ở 4 bit thấp và q[j+16] ở 4 bit cao.
//
// ■ ĐỀ BÀI (làm ở Lab 1; Lab 2 và Lab 3 dùng lại)
//     TODO 1a  quantize_row_q8   TODO 1b  dequantize_row_q8
//     TODO 1c  quantize_row_q4   TODO 1d  dequantize_row_q4
//   Chạy lab1_quantize để kiểm tra.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

constexpr int QK = 32;

struct BlockQ8 {
    float  d;
    int8_t qs[QK];
};

struct BlockQ4 {
    float   d;
    uint8_t qs[QK / 2];
};

// TODO(1a): quantize một hàng k phần tử (k chia hết cho QK) sang Q8.
//   Với mỗi khối b:
//     amax = max |x| trong khối;  d = amax / 127;  id = (d != 0) ? 1/d : 0
//     y[b].d = d;  y[b].qs[j] = (int8_t) lrintf(x[j] * id)     (làm tròn tới số gần nhất)
inline void quantize_row_q8(const float* x, BlockQ8* y, int k)
{
    //>>>
    for (int b = 0; b < k / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0.0f;
        for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int j = 0; j < QK; ++j) y[b].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
    //<<<
}

// TODO(1b): giải nén Q8 -> float:  y[b*QK + j] = x[b].d * x[b].qs[j]
inline void dequantize_row_q8(const BlockQ8* x, float* y, int k)
{
    //>>>
    for (int b = 0; b < k / QK; ++b)
        for (int j = 0; j < QK; ++j) y[b * QK + j] = x[b].d * x[b].qs[j];
    //<<<
}

// TODO(1c): quantize sang Q4 (cách của ggml Q4_0):
//   max = phần tử có |x| lớn nhất trong khối (GIỮ DẤU);  d = max / -8;  id = d ? 1/d : 0
//   q = min(15, (int)(x * id + 8.5f))         -> q ∈ [0, 15], giá trị thật = (q - 8) * d
//   y[b].qs[j] = q[j] | (q[j + 16] << 4)      với j = 0..15
//   (Vì sao chia cho -8? Để phần tử lớn nhất rơi đúng vào -8, mức có trị tuyệt đối lớn nhất.)
inline void quantize_row_q4(const float* x, BlockQ4* y, int k)
{
    //>>>
    for (int b = 0; b < k / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < QK; ++j)
            if (std::fabs(xb[j]) > amax) { amax = std::fabs(xb[j]); vmax = xb[j]; }
        const float d = vmax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int j = 0; j < QK / 2; ++j) {
            const int q0 = std::min(15, (int)(xb[j] * id + 8.5f));
            const int q1 = std::min(15, (int)(xb[j + QK / 2] * id + 8.5f));
            y[b].qs[j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    //<<<
}

// TODO(1d): giải nén Q4 -> float:
//   y[b*QK + j]      = ((qs[j] & 0x0F) - 8) * d
//   y[b*QK + j + 16] = ((qs[j] >> 4)   - 8) * d
inline void dequantize_row_q4(const BlockQ4* x, float* y, int k)
{
    //>>>
    for (int b = 0; b < k / QK; ++b)
        for (int j = 0; j < QK / 2; ++j) {
            y[b * QK + j]          = ((x[b].qs[j] & 0x0F) - 8) * x[b].d;
            y[b * QK + j + QK / 2] = ((x[b].qs[j] >> 4) - 8) * x[b].d;
        }
    //<<<
}
