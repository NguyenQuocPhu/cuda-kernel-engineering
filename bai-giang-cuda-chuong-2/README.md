# Bộ bài giảng — Chương 2: Lập trình GPU trong CUDA

Bộ **9 bài giảng nền tảng** tiếng Việt, biên soạn từ **NVIDIA CUDA Programming Guide v13.5**:
**1.2 Mô hình lập trình**, **1.3 Nền tảng CUDA** và **2.1–2.7**. Mỗi bài có bản HTML để đọc/trình chiếu,
bản Markdown để chỉnh sửa, dữ liệu crawl gốc và hình ảnh.

Kèm theo là **track Thực chiến — Inference & Serving trên một GPU RTX**: 4 module production
+ 1 capstone có script chạy thật (`capstone/`).

## Lộ trình học-để-dùng (cập nhật 27/11/2026)

Mỗi bài giờ có thư mục **`labs/`**: file `.cu`/`.cpp`/`.py` chạy được ngay, có `// TODO` để bạn viết, tự kiểm tra đúng/sai và tự đo tốc độ. Tổng cộng có **30 lab** và **1 project**, tất cả đã chạy thử trên GTX 1650 4 GB + Ryzen 5 5500U.

```text
1.2 → 2.1 → 2.3 → 2.8 → 3.1 → 3.2 → project mini-LLM
        (2.2, 2.5, 2.6, 2.7 học xen kẽ khi cần · 2.4 để sau)
```

| Bài | Lab | Ưu tiên | Bạn làm ra |
|---|---:|---|---|
| 2.1 CUDA C++ | 3 | học ngay | vecAdd đo từng chặng, grid 2D, săn bug với compute-sanitizer |
| 2.2 CUDA Python | 2 | tùy chọn | PyTorch GPU; kernel RMSNorm gọi từ Python qua DLL + ctypes |
| 2.3 Kernel SIMT | 8 | **học ngay** | coalescing, transpose, reduction, divergence, occupancy, histogram, softmax |
| 2.4 Kernel Tile | — | để sau | (cuTile cần GPU/toolkit mới) |
| 2.5 Async | 3 | khi cần | bấm giờ đúng, pipeline nhiều stream, CUDA graph |
| 2.6 Memory | 3 | khi cần | pageable vs pinned, unified memory, zero-copy |
| 2.7 NVCC | 2 | đọc lướt | cờ biên dịch vs độ chính xác, separate compilation + LTO |
| **2.8 Matmul & Roofline** *(mới)* | 3 | **học ngay** | roofline của máy bạn, SGEMM 5 bậc, GEMV cho decode |
| **3.1 Kernel CPU** *(mới)* | 3 | **học ngay** | cache/RAM, matmul AVX2 + OpenMP, GEMV CPU |
| **3.2 Quantization** *(mới)* | 3 | **học ngay** | Q8/Q4, int8 dot trên CPU và GPU, cái bẫy fallback |
| **Project mini-LLM** *(mới)* | 10 mốc | đích đến | inference engine Llama: CPU/GPU, fp32/int8, CUDA graph |

### Soạn và chạy code ngay trong trang (Lab runner)

```powershell
cd bai-giang-cuda-chuong-2
node tools/serve.js
# mở http://127.0.0.1:4173/  (KHÔNG mở bằng file:// — khi đó không chạy được code)
```

- **Trong bài giảng:** cạnh mỗi link `labs/exercises/...` có nút **▶ Làm ngay**. Bấm vào sẽ mở **bảng soạn code ở cạnh phải**, con trỏ nhảy tới TODO đầu tiên. Bài giảng co lại bên trái, vẫn đọc và cuộn được, và giữ nguyên đoạn bạn đang đọc. Kéo mép trái của bảng để đổi độ rộng (trình duyệt nhớ lại cho lần sau), nhấp đúp mép đó để về mặc định. Bấm ✕ để đóng. Màn hình hẹp hơn 900 px thì bảng phủ toàn màn hình, đóng bằng Esc.
- **Ctrl+S** lưu thẳng vào `exercises/` trên máy (nên mở bằng VS Code cũng thấy bài làm). **Ctrl+Enter** lưu, build và chạy trên GPU/CPU của bạn; kết quả stream về khung bên phải, dòng `OK` tô xanh, `FAIL` và lỗi tô đỏ.
- **Bảng ghi số đo:** các ô trống trong bảng "Dự đoán / Đo được / Máy bạn" của bài giảng gõ trực tiếp được. Enter nhảy sang ô kế tiếp, Shift+Enter quay lại. Số được lưu ngay trong trình duyệt, và khi server chạy thì lưu thêm vào `<bài>/labs/my-notes.json`, nên đổi trình duyệt hay xóa cache cũng không mất. Mở bằng `file://` vẫn ghi được, nhưng chỉ lưu trong trình duyệt đó.
- **Đọc kết quả:** cuối mỗi lần chạy có một dòng tổng kết: `✓ N dòng OK`, `✗ còn N dòng FAIL`, hoặc "lab này không tự chấm" (với các lab chỉ đo số như Lab 0). Đừng chỉ nhìn `exit 0`: nhiều lab vẫn thoát 0 dù có dòng FAIL.
- **Chạy lời giải:** so số đo với bản của bạn. **Xem lời giải** phải xác nhận trước khi mở. **Khôi phục đề** đưa file về bản gốc.
- **Ô "cờ thêm":** truyền cờ cho nvcc/cl, ví dụ `-use_fast_math` hoặc `/Qvec-report:2`.
- **Trang toàn màn hình** `http://127.0.0.1:4173/runner/` có đủ mọi bài, kể cả project mini-LLM.
- **An toàn:** server chỉ nghe ở 127.0.0.1, chỉ ghi được vào `exercises/`, và chỉ chạy các lệnh build/chạy lab có sẵn (không chạy lệnh tùy ý). Mỗi lúc chỉ chạy một việc, giới hạn 10 phút.
- **Bài làm không bị ghi đè:** `make-exercises.js`/`sync-labkit.js` nhớ hash bản đã sinh, nên file bạn đã sửa sẽ được giữ nguyên. Muốn làm lại từ đầu thì bấm "Khôi phục đề", hoặc chạy `node make-exercises.js --reset <file>`.

Cấu trúc mỗi thư mục lab:

```text
<bài>/labs/
├── exercises/   bản bạn làm (TODO trống)
├── solutions/   lời giải — chỉ mở khi đã thử xong
├── build.ps1    .\build.ps1 -Lab lab1 -Run   |   -Src solutions   |   -Flags "..." -Out tên
├── build.sh     Linux/WSL
└── README.md    bảng lab + số tham chiếu (ẩn trong mục thu gọn)
```

Bộ công cụ chung nằm ở `tools/labkit/`. Sau khi sửa lời giải hoặc công cụ, chạy `node tools/sync-labkit.js` để đồng bộ vào mọi bài và sinh lại `exercises/`.

## Mở bài giảng

Mở `index.html` để xem mục lục chương, sau đó chọn từng bài:

| # | Bài giảng | Thư mục | Thời lượng |
|---|---|---|---|
| — | 1.2 Mô hình lập trình CUDA | `1-2-programming-model/index.html` | 90 phút |
| — | 1.3 Nền tảng CUDA | `../bai-giang-cuda-platform/index.html` | 90 phút |
| 1 | 2.1 CUDA C++ nhập môn | `2-1-intro-cuda-cpp/index.html` | 90 phút |
| 2 | 2.2 CUDA Python nhập môn | `2-2-intro-cuda-python/index.html` | 75 phút |
| 3 | 2.3 Viết kernel SIMT | `2-3-simt-kernels/index.html` | 120 phút |
| 4 | 2.4 Viết kernel Tile | `2-4-tile-kernels/index.html` | 150 phút |
| 5 | 2.5 Thực thi bất đồng bộ | `2-5-async-execution/index.html` | 110 phút |
| 6 | 2.6 Bộ nhớ hợp nhất và hệ thống | `2-6-memory/index.html` | 90 phút |
| 7 | 2.7 NVCC và công cụ biên dịch | `2-7-nvcc/index.html` | 90 phút |
| 8 | 2.8 Nhân ma trận và Roofline *(mới)* | `2-8-matmul-roofline/index.html` | 120 phút |
| 9 | 3.1 Kernel trên CPU *(mới)* | `3-1-cpu-kernels/index.html` | 120 phút |
| 10 | 3.2 Quantization kernel *(mới)* | `3-2-quantization/index.html` | 90 phút |
| ★ | Project mini-LLM *(mới)* | `project-minillm/README.md` | 10–20 giờ |

Bài 1.3 — Nền tảng CUDA (điều kiện tiên quyết) nằm ở
`../bai-giang-cuda-platform/index.html`.

## Học chủ động — CUDA Studio

Mở **`studio/index.html`** để học theo phiên, không phải đọc bài giảng.

Có **14 module · 90 trạm**: 9 bài nền tảng (1.2, 1.3, 2.1–2.7), 4 module thực chiến, 1 capstone.

Mỗi bài có 5–7 **trạm tư duy**:

1. **Tình huống** — một lỗi/Quyết định thực tế, bạn viết giả thuyết trước.
2. **Dự đoán** — đoán kết quả của một đoạn code/cấu hình.
3. **Kiểm chứng** — chọn đáp án, giải thích lý do.
4. **Phản biện** — đánh giá một tuyên bố mạnh, tìm phản ví dụ.
5. **Thiết kế / Tìm kiếm** — áp dụng hoặc tra nguồn, ghi lại điều còn nghi ngờ.
6. **Mang theo** — câu hỏi và ghi chú cho lần học sau.

Cơ chế:

- Nút “Mở góc nhìn kỹ thuật” **bị khóa** cho đến khi bạn viết đủ một câu (và chọn đáp án/lập trường nếu có).
- Không có đáp án nào được đưa ra trước khi bạn dự đoán.
- **Sổ tay** bên phải tự lưu câu trả lời, câu hỏi, và có thể **xuất Markdown**.
- Tiến độ lưu bằng `localStorage`; mở lại vẫn còn.
- Góc nhìn kỹ thuật được ghi rõ là “một cách lý giải, không phải chân lý cuối” để bạn phản biện.

Bản đọc đầy đủ vẫn nằm ở các thư mục `2-x/`; Studio là **chế độ học**, các trang đó là **tài liệu tham khảo**.

## Track Thực chiến — Inference & Serving

Mỗi bài nền tảng kết thúc bằng một **Production Lens**: một hiện tượng thật (GPU util thấp, KV cache đầy, 10 request timeout...) để nối kiến thức nền với vận hành.

Track riêng gồm:

| Module | Nội dung |
|---|---|
| P1 | Từ `model.generate()` xuống GPU: stack, prefill vs decode |
| P2 | Đo TTFT, TPOT, throughput, p95, benchmark đúng |
| P3 | Tối ưu trên RTX: VRAM, KV cache, precision, quantization, serving engine |
| P4 | Serving & vận hành: FastAPI/SSE, một GPU một worker, load test, health/metrics |
| C1 | Capstone: baseline → profile → tối ưu → serve → memo production |

Capstone dùng các script trong `capstone/`; chạy được trên một GPU consumer (8–24 GB) với model nhỏ.
Luồng khuyến nghị: **đo baseline → profile → tối ưu từng bước → load test → viết memo**, không nhảy thẳng vào vLLM/TensorRT-LLM.

## Cấu trúc mỗi bài

```text
2-x-ten-bai/
├── index.html        # bản trình bày (CSS/JS nhúng sẵn)
├── bai-giang.md      # nội dung gốc để chỉnh sửa
├── lecture.json      # metadata hiển thị (hero, prev/next, figure class)
├── data/
│   ├── source.html   # HTML gốc tải từ docs.nvidia.com
│   ├── source.txt    # văn bản trích xuất, dễ đọc
│   └── metadata.json # URL, phiên bản, danh sách ảnh
└── images/
    ├── *.png         # ảnh gốc
    └── web/*.png     # ảnh đã resize cho web
```

```text
studio/
├── index.html      # CUDA Studio — sổ tay học chủ động
├── intro.js        # 1.2 + 1.3 — hai module nhập môn
├── content.js      # 7 bài Chương 2 × 5–6 trạm + Production Lens
├── production.js   # P1–P4 + Capstone (inference & serving)
├── studio.css
└── studio.js       # engine: khóa reveal, lưu localStorage, xuất Markdown
```

```text
capstone/
├── README.md       # brief + metrics + checklist production
├── baseline.py     # TTFT/TPOT/throughput/VRAM
├── profile.py      # torch.profiler, top kernel, trace
├── serve.py        # FastAPI + SSE, một GPU một worker
├── load_test.py    # p50/p95, throughput, lỗi
├── requirements.txt
└── Dockerfile
```

## Chạy nhanh

Mở trực tiếp `studio/index.html` cũng được. Nếu muốn **lưu tiến độ ổn định** và tránh giới hạn `file://`, chạy static server:

```bash
node tools/serve.js
# Mở http://127.0.0.1:4173/studio/
```

## Dựng lại HTML

Không cần thư viện ngoài, chỉ cần Node.js:

```bash
node tools/build.js 2-1-intro-cuda-cpp
node tools/build.js 2-2-intro-cuda-python
# ... hoặc dựng tất cả:
Get-ChildItem -Directory | Where-Object { $_.Name -match '^2-' } | ForEach-Object { node tools/build.js $_.Name }
```

Script đọc `bai-giang.md` + `lecture.json`, nhúng `assets/lecture.css`, `assets/chapter.css`,
`assets/lecture.js`, rồi ghi `index.html`.

Trích xuất lại văn bản từ HTML gốc:

```bash
node tools/extract.js 2-1-intro-cuda-cpp
```

## Ghi chú

- Nội dung gốc © 2007–2026 NVIDIA Corporation & affiliates; dùng cho mục đích giảng dạy.
- Hình ảnh được tải từ tài liệu chính thức và giữ nguyên bản quyền.
- Các bài 2.1 và 2.2 không có hình trong nguồn; 2.1 dùng thêm hình minh hoạ thread grid từ §2.3.
- Ảnh gốc kích thước lớn được giữ trong `images/`, bản `images/web/` đã resize để tải nhanh.
- Giao diện dùng bộ font nhúng sẵn trong `assets/fonts/`: **Be Vietnam Pro** (nội dung), **Newsreader** (tiêu đề), **JetBrains Mono** (nhãn/code) — SIL Open Font License, tải qua Google Fonts. Chạy `node tools/fetch-fonts.js` nếu cần tải lại.
- Bài 1.3 (`../bai-giang-cuda-platform/`) đã được cập nhật cùng ngôn ngữ thị giác và có liên kết qua lại với chương này.
