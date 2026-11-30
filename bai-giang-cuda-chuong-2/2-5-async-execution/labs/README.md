# Lab thực chiến — Bài 2.5 Thực thi bất đồng bộ

| Lab | Bạn viết | Câu hỏi chính |
|---|---|---|
| 1 async timing | `time_with_events` | Vì sao bấm giờ quanh lệnh launch ra gần 0? Launch tốn bao nhiêu µs? |
| 2 streams overlap | `run_pipelined` | Chồng copy lên kernel được bao nhiêu? |
| 3 CUDA graph | `build_graph` | Graph cứu được bao nhiêu thời gian cho bước decode? |

```powershell
.\build.ps1 -Lab lab1 -Run                  # bản bài tập
.\build.ps1 -Src solutions -Lab lab1 -Run   # lời giải
nsys profile -o lab2 bin\solutions\lab2_streams_overlap.exe   # xem timeline
```

Đề bài nằm trong phần 11 của [bài giảng](../index.html).

## Số tham chiếu (GTX 1650 4 GB, Windows)

<details>
<summary>Chỉ mở sau khi đã có số của riêng bạn</summary>

**Lab 1:**
- `std::chrono` quanh launch, không sync: **0.009 ms**.
- Có sync: 6.87 ms. Bằng event: 6.84 ms.
- Một lần launch tốn **~7.3 µs**. 300 kernel/token tương đương ~2.2 ms/token chỉ cho launch, tức tối đa ~450 token/s dù kernel không tốn gì.

**Lab 2** (256 MB, `asyncEngineCount = 2`):
- Từng chặng: H2D 42.4 ms, kernel 13.4 ms, D2H 40.6 ms.
- Tuần tự: 92.2 ms. 4 stream: 57.8 ms (4 chunk) → 48.7 ms (32 chunk), tức **1.90×**.
- Trần lý thuyết là 96.4 / 42.4 = 2.27×, nên đạt **84%**.

**Lab 3:** launch thường 2.23 ms/bước (7.4 µs/kernel); CUDA graph 0.45 ms/bước (1.5 µs/kernel), tức **nhanh hơn 4.9×**.

</details>
