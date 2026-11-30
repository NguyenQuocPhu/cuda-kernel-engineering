/* Nội dung các phiên học chủ động.
   Mỗi station là một lượt tư duy: viết trước, mở góc nhìn sau. */

window.CUDA_LESSONS = [
  {
    id: "2-1",
    number: "2.1",
    title: "CUDA C++ nhập môn",
    short: "Kernel, bộ nhớ, đồng bộ",
    time: "90 phút",
    reference: "../2-1-intro-cuda-cpp/index.html",
    driving: "Làm sao biết một kernel chạy đúng trên mọi kích thước mảng — không chỉ máy của bạn?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Kernel chạy “ổn” trên máy bạn, nhưng sai trên mảng lớn",
        body: `
          <p>Đồng nghiệp đưa bạn một kernel <code>vecAdd</code>. Với <code>n = 1024</code>, launch <code>&lt;&lt;&lt;1, 256&gt;&gt;&gt;</code>, kết quả đúng. Với <code>n = 1_000_000</code>, 256 phần tử đầu đúng, phần còn lại không thay đổi.</p>
          <p>Trước khi mở code, bạn sẽ kiểm tra <strong>giả thuyết nào trước</strong>? Viết 2–3 khả năng và lý do bạn ưu tiên chúng.</p>
        `,
        placeholder: "Mình sẽ kiểm tra... vì...",
        minChars: 25,
        hints: [
          "Có bao nhiêu thread thực sự được launch?",
          "Kernel có biết độ dài mảng không?",
          "Có thread nào chạm vào phần tử ngoài biên không?"
        ],
        reveal: `
          <p>Hai lỗi lồng nhau: grid chỉ có <strong>một block</strong>, nên chỉ 256 thread được chạy; và nếu kernel không có bounds check, các thread dư có thể truy cập ngoài mảng.</p>
          <p>Câu hỏi đúng không phải “code có chạy không?”, mà là “<em>code có chạy đúng với mọi n không?</em>”. Hãy tách: execution configuration có phủ đủ dữ liệu? kernel có tự bảo vệ biên? kết quả có được kiểm tra độc lập?</p>
        `,
        source: "§2.1.2 — Launching Kernels; §2.1.2.3 — Thread and Grid Index Intrinsics"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "1000 phần tử, 256 thread/block, chia nguyên",
        body: `
          <p>Một bạn viết:</p>
          <pre><code>int threads = 256;
int blocks = 1000 / threads;   // 3
vecAdd&lt;&lt;&lt;blocks, threads&gt;&gt;&gt;(A, B, C, n);</code></pre>
          <p>Bao nhiêu phần tử được xử lý? Điều gì xảy ra với phần còn lại? <strong>Dự đoán trước khi mở góc nhìn.</strong></p>
        `,
        placeholder: "Mình nghĩ kernel sẽ xử lý... vì...",
        minChars: 20,
        hints: [
          "1000 / 256 bằng bao nhiêu?",
          "3 block × 256 thread = bao nhiêu thread?",
          "232 phần tử cuối sẽ do thread nào xử lý?"
        ],
        reveal: `
          <p><code>1000 / 256 = 3</code> (chia nguyên), nên chỉ có <strong>768 thread</strong> được chạy. 232 phần tử cuối không được xử lý — không có lỗi, chỉ là kết quả thiếu.</p>
          <p>Đúng ra phải làm tròn lên: <code>blocks = (n + threads - 1) / threads</code> hoặc <code>cuda::ceil_div(n, threads)</code>, và thêm <code>if (i &lt; n)</code> trong kernel. Đây là lý do bounds check không phải “code cho đẹp”: nó là một phần của hợp đồng đúng đắn.</p>
        `,
        source: "§2.1.2.3.1 — Bounds Checking"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Phát biểu nào sai?",
        body: `
          <p>Chọn phát biểu bạn cho là <strong>sai</strong>, rồi viết một câu giải thích. Đừng chọn theo cảm giác “nghe quen thuộc”.</p>
        `,
        options: [
          {
            text: "Kernel launch trả về ngay, trước khi kernel chạy xong.",
            correct: false,
            explain: "Đây là bất đồng bộ cơ bản của CUDA; muốn chắc kernel xong phải synchronize hoặc chờ event."
          },
          {
            text: "cudaDeviceSynchronize() chờ mọi công việc đã phát trên GPU.",
            correct: false,
            explain: "Nó chờ toàn bộ công việc trên mọi stream của mọi host thread — đôi khi quá thô."
          },
          {
            text: "cudaGetLastError() có thể phát hiện lỗi cấu hình launch.",
            correct: false,
            explain: "Nó chỉ phát hiện lỗi cấu hình/trạng thái lỗi trước đó; không chứng minh kernel đã chạy đúng."
          },
          {
            text: "Kernel có thể trả về float để host dùng ngay.",
            correct: true,
            explain: "Kernel phải trả về void; kết quả ghi ra global/unified memory rồi host đọc sau khi đồng bộ."
          }
        ],
        answerLabel: "Vì sao bạn chọn phát biểu đó?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Kernel có kiểu trả về gì?",
          "Host đọc kết quả từ đâu?",
          "Một lỗi launch có giống một lỗi thực thi không?"
        ],
        reveal: `
          <p>Kernel là <code>void</code>; nó giao tiếp với host qua bộ nhớ, không qua giá trị trả về. Và ngay cả <code>cudaGetLastError()</code> trả về <code>cudaSuccess</code> sau launch cũng <strong>không</strong> có nghĩa kernel đã chạy đúng: nó chỉ xác nhận cấu hình launch không bị từ chối.</p>
          <p>Muốn kiểm tra thực thi, cần synchronize rồi kiểm tra lỗi; muốn kiểm tra <em>đúng đắn</em>, cần so sánh kết quả với một implementation độc lập.</p>
        `,
        source: "§2.1.7 — Error Checking in CUDA"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Unified memory luôn là lựa chọn tốt nhất”",
        claim: "Cứ dùng cudaMallocManaged là code ngắn hơn và luôn nhanh hơn explicit memory, nên không cần học cudaMalloc/cudaMemcpy.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường của bạn. Sau đó viết một lý do và <strong>một tình huống cụ thể</strong> mà tuyên bố này có thể sai (hoặc đúng).</p>
        `,
        placeholder: "Mình nghĩ... vì... Ví dụ...",
        minChars: 25,
        hints: [
          "Chi phí migrate nằm ở đâu?",
          "Dữ liệu có được dùng lại nhiều lần không?",
          "Pinned memory và prefetch có vai trò gì?"
        ],
        reveal: `
          <p>Unified memory giảm công việc lập trình, nhưng không miễn phí: driver phải migrate page, xử lý first-touch, có thể page-fault; chi phí phụ thuộc OS, kiến trúc, kích thước dữ liệu và cách truy cập.</p>
          <p>Explicit memory cho bạn kiểm soát thời điểm copy, pinned buffer, prefetch và overlap. Với workload nhỏ hoặc prototype, unified thường tiện hơn; với pipeline lớn, explicit có thể thắng rõ. Từ “luôn” là điểm đáng ngờ.</p>
        `,
        source: "§2.1.3 — Memory in GPU Computing; §2.6 — Unified and System Memory"
      },
      {
        id: "s5",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Tìm một nguồn, tìm một mâu thuẫn",
        body: `
          <p>Đừng chỉ đọc thêm. Hãy tìm <strong>một nguồn</strong> nói về chi phí của unified memory, rồi ghi lại:</p>
          <ol>
            <li>Nguồn (tên + link).</li>
            <li>Một điều bạn thấy đáng ngờ, hoặc mâu thuẫn với điều bài giảng nói.</li>
            <li>Một thí nghiệm nhỏ bạn có thể làm để kiểm chứng.</li>
          </ol>
          <p>Gợi ý tìm kiếm:</p>
        `,
        queries: [
          {
            label: "CUDA unified memory migration cost",
            url: "https://www.google.com/search?q=CUDA+unified+memory+migration+cost"
          },
          {
            label: "NVIDIA docs: cudaMemPrefetchAsync",
            url: "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html"
          },
          {
            label: "CUDA unified memory performance benchmark",
            url: "https://www.google.com/search?q=CUDA+unified+memory+performance+benchmark"
          }
        ],
        placeholder: "Nguồn: ...\nĐiều đáng ngờ: ...\nThí nghiệm: ...",
        minChars: 40,
        hints: [
          "Tìm cả tài liệu chính thức và blog thực nghiệm.",
          "Chú ý khác biệt Linux HMM/ATS và Windows/WSL.",
          "Ghi lại điều kiện thí nghiệm, không chỉ kết luận."
        ],
        reveal: `
          <p>Không có “đáp án” cố định ở đây. Một nguồn tốt thường nói rõ <em>điều kiện</em>: kích thước dữ liệu, GPU, OS, driver, cách truy cập. Nếu một bài viết nói “unified memory nhanh/chậm” mà không nêu điều kiện, hãy đặt dấu hỏi.</p>
          <p>Đọc thêm: <a href="https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html" target="_blank" rel="noopener">CUDA Guide §2.6</a> và thử đo bằng Nsight Systems/Compute trên máy của bạn.</p>
        `,
        source: "§2.6 — Unified and System Memory"
      },
      {
        id: "s6",
        type: "reflect",
        kicker: "MANG THEO",
        title: "Ba câu hỏi cho lần review tới",
        body: `
          <p>Nếu ngày mai bạn review kernel CUDA của người khác, <strong>ba câu hỏi đầu tiên</strong> bạn sẽ hỏi là gì?</p>
          <p>Và điều gì trong bài này bạn vẫn chưa thực sự chắc? Viết ra để mang theo — không cần trả lời ngay.</p>
        `,
        placeholder: "1. ...\n2. ...\n3. ...\nĐiều mình còn chưa chắc: ...",
        minChars: 30,
        hints: [
          "Hỏi về execution configuration trước hay kết quả trước?",
          "Hỏi về cách kiểm chứng, không chỉ cách viết.",
          "Câu hỏi nào sẽ khiến người kia phải mở code ra?"
        ],
        reveal: "",
        source: "Tổng hợp từ §2.1"
      }
    ]
  },
  {
    id: "2-2",
    number: "2.2",
    title: "CUDA Python nhập môn",
    short: "Kernel Python, CuPy",
    time: "75 phút",
    reference: "../2-2-intro-cuda-python/index.html",
    driving: "Khi nào nên viết kernel Python thay vì gọi thư viện có sẵn?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Notebook chậm gấp 20 lần dù đã “dùng GPU”",
        body: `
          <p>Một notebook Python chuyển dữ liệu sang GPU, chạy kernel Numba, rồi copy kết quả về CPU. Thời gian vẫn chậm gấp 20 lần NumPy. Bạn sẽ kiểm tra <strong>thứ tự nào trước</strong>? Viết 2–3 giả thuyết.</p>
        `,
        placeholder: "Mình sẽ đo... vì...",
        minChars: 25,
        hints: [
          "Thời gian nằm ở kernel hay ở copy?",
          "Có bao nhiêu lần synchronize?",
          "Dữ liệu có nằm sẵn trên GPU giữa các bước không?"
        ],
        reveal: `
          <p>Ba nghi phạm lớn: <strong>copy CPU↔GPU</strong>, <strong>đồng bộ/khởi tạo kernel</strong>, và <strong>kernel chưa đủ lớn để bù overhead</strong>. Ngoài ra: dtype, block size, và việc tạo lại kernel JIT mỗi lần chạy.</p>
          <p>Đo riêng từng phần trước khi tối ưu. Một kernel 50 microsecond không thể “cứu” một copy 5 millisecond.</p>
        `,
        source: "§2.2 — Intro to CUDA Python"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Launch với 2048 thread/block",
        body: `
          <p>Bạn gọi:</p>
          <pre><code>vecadd[grid_size, 2048](a, b, c, n)</code></pre>
          <p>Chuyện gì xảy ra? Kernel chạy chậm hơn, chạy sai, hay không launch được? Dự đoán trước.</p>
        `,
        placeholder: "Mình nghĩ...",
        minChars: 15,
        hints: [
          "Giới hạn thread/block trên GPU hiện nay là bao nhiêu?",
          "Đây là lỗi cấu hình hay lỗi dữ liệu?",
          "Python sẽ báo lỗi theo cách nào?"
        ],
        reveal: `
          <p>Không launch được: block tối đa là <strong>1024 thread</strong>. CUDA Python ném exception <code>CUDA_ERROR_INVALID_VALUE</code> (hoặc tương đương), không chạy chậm hơn.</p>
          <p>Đây là lỗi cấu hình, xảy ra trước khi kernel thực thi. Đừng nhầm với lỗi truy cập bộ nhớ bên trong kernel.</p>
        `,
        source: "§2.2.2 — SIMT Kernels in Python"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Điều nào đúng về CuPy ndarray?",
        body: `
          <p>Chọn phát biểu bạn cho là đúng nhất. Sau đó viết một câu giải thích — đừng chỉ dựa vào tên thư viện.</p>
        `,
        options: [
          {
            text: "Có thể truyền trực tiếp vào hàm NumPy mà không cần copy.",
            correct: false,
            explain: "NumPy không hiểu device array; thường sẽ lỗi hoặc copy ngầm tùy hàm. Hãy dùng cp.asnumpy() khi thật cần."
          },
          {
            text: "Nằm trên GPU, không tự copy ngầm giữa host và device.",
            correct: true,
            explain: "CuPy cố ý không copy ngầm vì copy rất tốn kém; lập trình viên phải chọn thời điểm copy."
          },
          {
            text: "Mọi phép gán đều tự động đồng bộ với CPU.",
            correct: false,
            explain: "Không. Kernel launch vẫn bất đồng bộ; copy/đọc kết quả mới có thể ngầm chờ, nhưng đừng dựa vào may mắn."
          },
          {
            text: "Không cần kiểm tra biên vì Numba tự kiểm tra như Python list.",
            correct: false,
            explain: "Không có bảo đảm đó. Truy cập ngoài biên trên device là hành vi không xác định; hãy truyền n và kiểm tra."
          }
        ],
        answerLabel: "Vì sao bạn chọn phát biểu đó?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "NumPy array nằm ở đâu?",
          "Copy ngầm có thể gây hậu quả gì?",
          "Numba CUDA có bật bounds check mặc định không?"
        ],
        reveal: `
          <p>CuPy ndarray là một đối tượng <strong>device-resident</strong>. Nó không tự copy sang host/device; đó là lựa chọn thiết kế để tránh chi phí ẩn. Và Numba CUDA không hứa kiểm tra biên cho mọi kiểu mảng — hãy tự bảo vệ.</p>
        `,
        source: "§2.2.3 — Memory in GPU computing"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Numba CUDA tự kiểm tra biên như Python list”",
        claim: "Vì Numba biên dịch Python sang GPU, nó sẽ tự kiểm tra biên cho mọi lần truy cập mảng, nên không cần viết if idx < n.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và viết một lý do. Nếu bạn từng thấy code mẫu không có bounds check, hãy nghĩ xem vì sao nó vẫn “chạy được” trong demo.</p>
        `,
        placeholder: "Mình nghĩ... vì...",
        minChars: 25,
        hints: [
          "Demo thường chọn kích thước chia hết cho block size — điều gì bị che giấu?",
          "Nếu truy cập ngoài biên, ai chịu trách nhiệm?",
          "Điều gì xảy ra khi n không chia hết?"
        ],
        reveal: `
          <p>Không. Numba CUDA biên dịch xuống code device; nó không tự biến mọi truy cập thành phép kiểm tra an toàn. Code mẫu “chạy được” thường vì kích thước may mắn hoặc vì lỗi chưa biểu hiện.</p>
          <p>Hãy truyền <code>n</code> và kiểm tra <code>idx &lt; n</code>. Đây là kỹ năng tối thiểu, không phải chi tiết phụ.</p>
        `,
        source: "§2.2.2.3 — Thread and Grid Index Intrinsics"
      },
      {
        id: "s5",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "cuda.core hay cuda.bindings?",
        body: `
          <p>Hai thành phần nghe giống nhau nhưng ở hai mức trừu tượng khác nhau. Tìm hiểu nhanh, rồi ghi lại:</p>
          <ol>
            <li>Khi nào bạn chọn <code>cuda.core</code>?</li>
            <li>Khi nào cần xuống <code>cuda.bindings</code>?</li>
            <li>Một rủi ro khi trộn nhiều lớp Python/CUDA.</li>
          </ol>
        `,
        queries: [
          {
            label: "NVIDIA cuda.core documentation",
            url: "https://nvidia.github.io/cuda-python/"
          },
          {
            label: "cuda.bindings vs cuda.core",
            url: "https://www.google.com/search?q=cuda-python+cuda.core+cuda.bindings"
          }
        ],
        placeholder: "Mình tìm được... Điều này có nghĩa...",
        minChars: 35,
        hints: [
          "Lớp nào gần với CUDA Runtime/Driver API hơn?",
          "Lớp nào phù hợp cho code ứng dụng hằng ngày?",
          "Có thể dùng chung trong một tiến trình không?"
        ],
        reveal: `
          <p><code>cuda.core</code> là giao diện Pythonic cho điều khiển CUDA; <code>cuda.bindings</code> là wrapper mỏng trên API C, phù hợp khi cần kiểm soát chi tiết hoặc tính năng chưa có ở lớp cao.</p>
          <p>Trộn hai lớp được, nhưng phải hiểu object/stream/context đang thuộc về ai. Đây là nơi lỗi “khó tái hiện” sinh ra.</p>
        `,
        source: "§2.2.1 — CUDA Python Ecosystem"
      }
    ]
  },
  {
    id: "2-3",
    number: "2.3",
    title: "Viết kernel SIMT",
    short: "Warp, shared memory, occupancy",
    time: "120 phút",
    reference: "../2-3-simt-kernels/index.html",
    driving: "Vì sao cùng một phép cộng, kernel này nhanh gấp 10 lần kernel kia?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Transpose 4096×4096 chậm bất thường",
        body: `
          <p>Một kernel transpose chạy đúng nhưng chỉ đạt 15% bandwidth. Bạn có 4096×4096 số float, block 32×32, mỗi thread một phần tử.</p>
          <p>Bạn sẽ kiểm tra <strong>giả thuyết nào trước</strong>: coalescing, bank conflict, occupancy, hay số block? Viết lý do.</p>
        `,
        placeholder: "Mình sẽ đo... vì...",
        minChars: 25,
        hints: [
          "Đọc và ghi có cùng kiểu truy cập không?",
          "Thread trong warp đang đi theo hàng hay cột?",
          "Shared memory có được dùng làm trung gian không?"
        ],
        reveal: `
          <p>Transpose là bài toán kinh điển vì <strong>một chiều đọc coalesced thì chiều ghi lại strided</strong>. Kiểm tra thứ tự: thread nào trong warp, địa chỉ nào, bao nhiêu transaction 32 byte.</p>
          <p>Shared memory có thể làm buffer để biến một trong hai chiều thành coalesced. Nhưng nếu không cẩn thận, bạn đổi coalescing lấy bank conflict.</p>
        `,
        source: "§2.3.4 — Memory Performance"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "32 thread, mỗi thread đọc 4 byte cách nhau 32 byte",
        body: `
          <p>Một warp có 32 thread. Mỗi thread đọc một <code>float</code> (4 byte), nhưng địa chỉ của các thread cách nhau đúng <strong>32 byte</strong>.</p>
          <p>Warp cần bao nhiêu transaction 32 byte? Hiệu suất sử dụng bộ nhớ khoảng bao nhiêu?</p>
        `,
        placeholder: "Mình đoán... transaction, vì...",
        minChars: 15,
        hints: [
          "Mỗi thread rơi vào một segment 32 byte riêng?",
          "32 thread × 32 byte = ?",
          "Dữ liệu thực sự dùng là bao nhiêu byte?"
        ],
        reveal: `
          <p>Mỗi thread kéo theo một transaction 32 byte riêng: <strong>32 transaction</strong>, tổng 1024 byte, trong khi chỉ dùng 128 byte → hiệu suất <strong>12.5%</strong>.</p>
          <p>Đây là trường hợp xấu nhất của coalescing. Cách sửa: cho các thread trong warp truy cập các phần tử nằm trong cùng các segment 32 byte, lý tưởng là liên tiếp.</p>
        `,
        source: "§2.3.4.1 — Coalesced Global Memory Access"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Cột hay hàng gây bank conflict?",
        body: `
          <p>Shared memory có 32 bank, mỗi bank 32 bit. Xét mảng <code>float tile[32][32]</code> và một warp đọc <strong>một cột</strong> (các phần tử cách nhau 32 word).</p>
          <p>Hiện tượng gì xảy ra?</p>
        `,
        options: [
          {
            text: "Không conflict vì mọi thread đọc cùng một cột.",
            correct: false,
            explain: "Cùng cột nhưng khác địa chỉ; các địa chỉ cách nhau 32 word ánh xạ vào cùng bank."
          },
          {
            text: "2-way conflict vì có 2 thread mỗi bank.",
            correct: false,
            explain: "Stride 32 làm tất cả thread rơi vào cùng một bank, không phải 2-way."
          },
          {
            text: "32-way conflict vì cả 32 thread cùng một bank.",
            correct: true,
            explain: "Đúng: stride 32 word khiến 32 thread truy cập 32 địa chỉ khác nhau trong cùng bank; truy cập bị serialize."
          }
        ],
        answerLabel: "Vì sao bạn chọn?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Bank index = địa chỉ word mod 32.",
          "Stride 32 word làm bank index thay đổi bao nhiêu?",
          "Padding thêm 1 cột sẽ thay đổi stride thành bao nhiêu?"
        ],
        reveal: `
          <p>Stride 32 → bank index không đổi → <strong>32-way conflict</strong>. Đổi thành <code>tile[32][33]</code> (padding 1 cột) làm stride thành 33; 33 mod 32 = 1, nên các thread đi qua các bank khác nhau.</p>
        `,
        source: "§2.3.4.2 — Shared Memory Access Patterns"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Block 1024 thread luôn nhanh hơn block 256”",
        claim: "Cứ tăng block size lên 1024 là kernel chạy nhanh hơn, vì có nhiều thread hơn làm việc cùng lúc.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và viết một tình huống cụ thể mà tuyên bố này có thể sai. Gợi ý: đừng chỉ nghĩ đến số thread, nghĩ đến tài nguyên mỗi SM.</p>
        `,
        placeholder: "Mình nghĩ... vì... Ví dụ...",
        minChars: 25,
        hints: [
          "Một SM chứa tối đa bao nhiêu thread/block?",
          "Register và shared memory của block ảnh hưởng gì?",
          "Block lớn có thể làm giảm số block resident không?"
        ],
        reveal: `
          <p>Số thread/block chỉ là một biến. Hiệu năng còn phụ thuộc <strong>occupancy</strong>, register/shared memory mỗi block, số block resident, divergence và phần dư ở block cuối.</p>
          <p>Block 1024 có thể làm giảm số block song song trên SM hoặc tăng register pressure. Không có “một con số tốt nhất” cho mọi kernel; phải đo.</p>
        `,
        source: "§2.3.7 — Kernel Launch and Occupancy"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Thiết kế lại transpose 32×32",
        body: `
          <p>Viết pseudo-code cho transpose dùng shared memory. Nêu rõ:</p>
          <ol>
            <li>Thứ tự load từ global vào shared.</li>
            <li>Vị trí <code>__syncthreads()</code>.</li>
            <li>Cách đổi index khi ghi ra global.</li>
            <li>Padding để tránh bank conflict.</li>
          </ol>
          <p>Chỉ ra <strong>hai chỗ dễ sai</strong> nhất.</p>
        `,
        placeholder: "Pseudo-code...\nHai chỗ dễ sai: ...",
        minChars: 40,
        hints: [
          "Load: threadIdx.x nên là chiều nào của global?",
          "Nếu thiếu sync, thread nào có thể đọc dữ liệu chưa ghi?",
          "Ghi ra global: đổi vai trò x và y như thế nào?"
        ],
        reveal: `
          <p>Một sketch:</p>
          <pre><code>__shared__ float tile[32][33];
int x = blockIdx.x * 32 + threadIdx.x;
int y = blockIdx.y * 32 + threadIdx.y;
tile[threadIdx.y][threadIdx.x] = a[y * n + x];
__syncthreads();
c[x * n + y] = tile[threadIdx.x][threadIdx.y];</code></pre>
          <p>Hai chỗ dễ sai: (1) thiếu <code>__syncthreads()</code> trước khi đọc shared; (2) quên padding hoặc đổi index sai làm mất coalescing/bank conflict. Ngoài ra còn biên cuối nếu n không chia hết 32.</p>
        `,
        source: "§2.3.4.2.1 — Matrix Transpose Example Using Shared Memory"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Đo cái gì trước khi tối ưu tiếp?",
        body: `
          <p>Tìm một metric hoặc công cụ trong Nsight Compute có thể giúp bạn kiểm chứng vấn đề coalescing/bank conflict. Ghi lại:</p>
          <ol>
            <li>Tên metric/công cụ.</li>
            <li>Nó đo điều gì.</li>
            <li>Một con số bạn kỳ vọng sẽ thay đổi sau khi sửa.</li>
          </ol>
        `,
        queries: [
          {
            label: "Nsight Compute memory workload analysis",
            url: "https://docs.nvidia.com/nsight-compute/"
          },
          {
            label: "CUDA coalesced memory transactions metric",
            url: "https://www.google.com/search?q=Nsight+Compute+coalesced+memory+transactions+metric"
          }
        ],
        placeholder: "Metric: ...\nĐo: ...\nKỳ vọng: ...",
        minChars: 35,
        hints: [
          "Tìm các nhóm metric Memory Workload / Scheduler.",
          "Phân biệt số transaction và bytes thực dùng.",
          "Đo trước và sau khi sửa, cùng một input."
        ],
        reveal: `
          <p>Không có một metric duy nhất. Hãy bắt đầu với nhóm <strong>Memory Workload Analysis</strong> (global/shared transactions, sectors, bank conflicts) và <strong>Occupancy</strong>. Điều quan trọng là so sánh <em>trước/sau</em> trên cùng một workload, không chỉ nhìn một con số đẹp.</p>
        `,
        source: "§2.3.4 — Memory Performance; Nsight Compute docs"
      }
    ]
  },
  {
    id: "2-4",
    number: "2.4",
    title: "Viết kernel Tile",
    short: "Tile, TMA, MMA",
    time: "150 phút",
    reference: "../2-4-tile-kernels/index.html",
    driving: "Khi nào nên nghĩ theo tile thay vì theo từng thread?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "GEMM chỉ đạt 30% tensor core",
        body: `
          <p>Một kernel GEMM SIMT truyền thống chạy đúng nhưng chỉ đạt khoảng 30% hiệu năng tensor core. Bạn được gợi ý chuyển sang CUDA Tile.</p>
          <p>Trước khi viết lại, bạn sẽ kiểm tra <strong>điều gì</strong> để biết tile có thực sự giúp? Viết 2–3 câu hỏi kỹ thuật.</p>
        `,
        placeholder: "Mình sẽ kiểm tra... vì...",
        minChars: 25,
        hints: [
          "Bottleneck nằm ở compute hay memory?",
          "Kernel hiện tại có dùng TMA/shared memory đúng không?",
          "Tile shape và alignment ảnh hưởng thế nào?"
        ],
        reveal: `
          <p>Đừng đổi mô hình lập trình chỉ vì “nghe mới”. Trước hết xác định bottleneck: memory traffic, tensor core utilization, occupancy, hay layout. Tile giúp compiler dùng TMA/tensor core tốt hơn <em>khi</em> bài toán có cấu trúc tile phù hợp; nó không tự sửa một thuật toán tồi.</p>
        `,
        source: "§2.4 — Writing Tile Kernels"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Tile shape (48, 64)",
        body: `
          <p>Bạn viết một tile có shape <code>(48, 64)</code>. Biên dịch có thành công không? Nếu không, vì sao?</p>
          <pre><code>auto t = ct::zeros&lt;ct::tile&lt;float, ct::shape&lt;48, 64&gt;&gt;&gt;();</code></pre>
        `,
        placeholder: "Mình đoán...",
        minChars: 15,
        hints: [
          "Mỗi chiều của tile phải có dạng gì?",
          "48 có phải lũy thừa của 2 không?",
          "Vì sao compiler cần shape biết trước?"
        ],
        reveal: `
          <p>Không hợp lệ: mỗi chiều tile phải là <strong>lũy thừa của 2</strong>. 48 không phải. Ngoài ra shape/dtype phải biết tại compile time để compiler sinh mã chuyên biệt và map xuống hardware.</p>
          <p>Hãy chọn 32, 64, 128… và kiểm tra ràng buộc của từng primitive (matmul, reduction) trong API reference.</p>
        `,
        source: "§2.4.4 — Creating Tiles"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Tile mép cuối nên load thế nào?",
        body: `
          <p>Array có kích thước không chia hết cho tile. Bạn cần đọc tile cuối, chỉ một phần nằm trong array.</p>
          <p>Lựa chọn nào đúng nhất?</p>
        `,
        options: [
          {
            text: "Dùng load() bình thường; phần ngoài biên sẽ tự bị bỏ.",
            correct: false,
            explain: "load() giả định tile nằm hoàn toàn trong biên; OOB là undefined behavior."
          },
          {
            text: "Dùng load_masked() để pad phần ngoài biên (mặc định 0) và store_masked() để bỏ ghi OOB.",
            correct: true,
            explain: "Đúng. Masked load/store xử lý tile mép an toàn; kiểm tra padding mode và biên."
          },
          {
            text: "Luôn dùng gather() vì nó nhanh hơn partition_view.",
            correct: false,
            explain: "Gather linh hoạt nhưng thường chậm hơn; partition_view có thể lower sang TMA."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "load() có kiểm tra biên không?",
          "Điều gì xảy ra với lane OOB?",
          "Store OOB có nên ghi hay bỏ?"
        ],
        reveal: `
          <p>Tile mép cần <strong>masked load/store</strong>. Trong Python, <code>PaddingMode.ZERO</code> và bounds checking mặc định giúp an toàn; trong C++, dùng <code>.load_masked()</code>/<code>.store_masked()</code> và mask phù hợp.</p>
        `,
        source: "§2.4.6.1.3 — Tile-Space Boundary Handling"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Tile chỉ là cú pháp đẹp hơn SIMT”",
        claim: "CUDA Tile chỉ giúp code ngắn hơn; compiler tự làm mọi thứ, nên không cần quan tâm alignment, hint hay ràng buộc của tile.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và viết một lý do. Hãy kể một ràng buộc cụ thể của tile mà bạn biết.</p>
        `,
        placeholder: "Mình nghĩ... vì... Ràng buộc...",
        minChars: 25,
        hints: [
          "Tile shape có cần compile-time không?",
          "TMA cần alignment bao nhiêu?",
          "Hint có ảnh hưởng code generation không?"
        ],
        reveal: `
          <p>Tile không chỉ là syntax. Nó áp ràng buộc: shape/dtype compile-time, mỗi chiều lũy thừa 2, tile function không gọi chéo SIMT, alignment 16 byte cho TMA, và hint chỉ là gợi ý compiler có thể bỏ qua.</p>
          <p>Compiler mạnh hơn SIMT ở việc map tile operation, nhưng không thay bạn quyết định layout, tile shape và boundary.</p>
        `,
        source: "§2.4.5, §2.4.11, §2.4.12"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Chọn tile cho GEMM 4096³",
        body: `
          <p>Phác thảo một thiết kế tile cho GEMM <code>C = A @ B</code>, A/B là FP16, C là FP32. Nêu:</p>
          <ol>
            <li>Tile shape cho A, B, C và accumulator.</li>
            <li>Cách partition view và K-loop.</li>
            <li>Cách xử lý cạnh M/N/K.</li>
            <li>Một lý do chọn FP32 accumulator.</li>
          </ol>
        `,
        placeholder: "Tile shape...\nK-loop...\nBoundary...",
        minChars: 45,
        hints: [
          "Bắt đầu với 128×128×32 hoặc 64×64×32.",
          "K-tile lẻ có thể zero-pad.",
          "Cạnh M/N có thể bỏ ghi OOB.",
          "FP16 input + FP32 accumulator giúp ổn định."
        ],
        reveal: `
          <p>Một thiết kế khả dĩ: A tile (128, 32), B tile (32, 128), C tile (128, 128), accumulator FP32. Partition view cho A/B/C; K-loop chạy <code>ceil(K/32)</code>; K-tile lẻ zero-pad; C lưu bằng store_masked.</p>
          <p>Đây không phải thiết kế duy nhất. Tile shape tối ưu phụ thuộc GPU, dtype, layout và thư viện. Hãy đo và thử nhiều cấu hình.</p>
        `,
        source: "§2.4.9.1 — Matrix Multiply"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "TMA cần điều kiện gì?",
        body: `
          <p>Tìm tài liệu về <code>ct::partition_view</code> hoặc TMA trong CUDA Tile. Ghi lại một điều kiện để compiler có thể lower load/store sang TMA, và một trường hợp không thể.</p>
        `,
        queries: [
          {
            label: "CUDA Tile partition view TMA",
            url: "https://docs.nvidia.com/cuda/cuda-tile/"
          },
          {
            label: "cuTile Python tiled view",
            url: "https://docs.nvidia.com/cuda/cutile-python/"
          }
        ],
        placeholder: "Điều kiện: ...\nKhông thể khi: ...",
        minChars: 30,
        hints: [
          "Alignment của pointer.",
          "Truy cập có cấu trúc hay gather.",
          "Compiler/hardware support."
        ],
        reveal: `
          <p>Gợi ý: TMA cần pointer alignment (thường 16 byte), layout/tile có cấu trúc, và hardware hỗ trợ. Gather/scatter từng phần tử hoặc shape quá bất thường khó lower sang TMA. Luôn kiểm tra API reference thay vì giả định.</p>
        `,
        source: "§2.4.12.2 — 16-Byte Alignment"
      }
    ]
  },
  {
    id: "2-5",
    number: "2.5",
    title: "Thực thi bất đồng bộ",
    short: "Streams, events, graphs",
    time: "110 phút",
    reference: "../2-5-async-execution/index.html",
    driving: "Làm sao để GPU không ngồi chờ dữ liệu — và làm sao biết nó thực sự không chờ?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Timeline có những khoảng trống lớn",
        body: `
          <p>Bạn mở Nsight Systems và thấy giữa các kernel có những khoảng trống dài. GPU không chạy gì trong lúc đó.</p>
          <p>Bạn sẽ kiểm tra <strong>nguyên nhân nào trước</strong>: copy, synchronize, default stream, hay thiếu stream? Viết lý do.</p>
        `,
        placeholder: "Mình sẽ kiểm tra... vì...",
        minChars: 25,
        hints: [
          "Khoảng trống nằm trước hay sau một copy?",
          "Có lệnh synchronize nào ở giữa không?",
          "Các kernel có nằm trong cùng một stream không?"
        ],
        reveal: `
          <p>Khoảng trống thường đến từ: copy không overlap, <code>cudaDeviceSynchronize</code>/stream sync quá sớm, default stream legacy, hoặc thiếu pinned memory khiến copy thành đồng bộ.</p>
          <p>Đừng sửa bằng cách thêm stream ngay. Hãy xác định <em>ai đang chờ ai</em> trên timeline trước.</p>
        `,
        source: "§2.5.1 — What is Asynchronous Concurrent Execution?"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Hai non-blocking stream có luôn chạy song song?",
        body: `
          <p>Bạn tạo hai stream non-blocking, launch một kernel vào mỗi stream. Chúng độc lập về dữ liệu.</p>
          <p>Chúng có <strong>luôn</strong> chạy đồng thời không? Điều gì có thể ngăn điều đó?</p>
        `,
        placeholder: "Mình nghĩ... vì...",
        minChars: 20,
        hints: [
          "Tài nguyên SM có đủ cho cả hai không?",
          "Có dependency nào qua default stream không?",
          "GPU nhỏ có thể chỉ chạy một kernel tại một thời điểm?"
        ],
        reveal: `
          <p>Không “luôn”. Non-blocking chỉ bỏ ràng buộc với legacy default stream; khả năng đồng thời còn phụ thuộc tài nguyên GPU, occupancy, dependency dữ liệu và scheduler.</p>
          <p>Hai stream là <em>điều kiện cần</em>, không phải bảo đảm. Hãy đo bằng timeline, không suy đoán.</p>
        `,
        source: "§2.5.5 — CUDA Stream Ordering; §2.5.6"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Default stream và blocking",
        body: `
          <p>Chọn phát biểu đúng về legacy default stream.</p>
        `,
        options: [
          {
            text: "Nó không đồng bộ với bất kỳ stream nào.",
            correct: false,
            explain: "Legacy default stream là blocking; nó đồng bộ với các blocking stream khác."
          },
          {
            text: "Nó đồng bộ với các blocking stream khác, có thể làm mất overlap.",
            correct: true,
            explain: "Đúng. Đây là lý do các kernel tưởng độc lập lại bị serialize khi chen default stream."
          },
          {
            text: "Nó chỉ ảnh hưởng đến memory copy, không ảnh hưởng kernel.",
            correct: false,
            explain: "Nó ảnh hưởng cả kernel launch lẫn copy."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Default stream còn gọi là gì?",
          "Blocking ở đây có nghĩa là chờ stream nào?",
          "Non-blocking stream khác gì?"
        ],
        reveal: `
          <p>Legacy default stream (stream 0) là <strong>blocking</strong>: operation trên đó chờ các blocking stream khác và ngược lại. Đó là lý do nhiều kernel “độc lập” vẫn bị serialize.</p>
          <p>Giải pháp: chỉ định stream rõ ràng, dùng non-blocking stream, hoặc per-thread default stream. Hiểu semantics trước khi tối ưu.</p>
        `,
        source: "§2.5.6.1 — Legacy Default Stream"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Cứ synchronize sau mỗi kernel là an toàn”",
        claim: "Gọi cudaDeviceSynchronize() ngay sau mỗi kernel là cách đúng và đủ nhanh để tránh mọi lỗi bất đồng bộ.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường. Viết một lý do và một tình huống mà cách này phá vỡ hiệu năng hoặc vẫn không đủ an toàn.</p>
        `,
        placeholder: "Mình nghĩ... vì... Ví dụ...",
        minChars: 25,
        hints: [
          "Synchronize làm gì với overlap?",
          "Nó có bắt được lỗi trong kernel không?",
          "Có cách chờ mịn hơn không?"
        ],
        reveal: `
          <p><code>cudaDeviceSynchronize</code> chờ <strong>mọi</strong> công việc trên mọi stream; nó phá overlap và có thể che mất vấn đề hiệu năng. Nó cũng chỉ là đồng bộ, không tự sửa lỗi logic.</p>
          <p>An toàn hơn về hiệu năng: chờ đúng stream/event; kiểm tra lỗi sau sync; dùng <code>CUDA_LAUNCH_BLOCKING</code> chỉ khi debug.</p>
        `,
        source: "§2.5.7 — Explicit Synchronization"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Pipeline ba stream",
        body: `
          <p>Bạn cần xử lý nhiều batch: copy H2D → kernel → copy D2H. Thiết kế pipeline dùng 3 stream để overlap.</p>
          <p>Vẽ/viết thứ tự operation, chỉ rõ nơi cần event và nơi cần synchronize. Nêu một dependency dễ bị bỏ sót.</p>
        `,
        placeholder: "Stream A: ...\nStream B: ...\nEvent: ...",
        minChars: 45,
        hints: [
          "Batch i+1 có thể copy trong khi kernel batch i chạy?",
          "Copy D2H của batch i cần chờ gì?",
          "Pinned memory ảnh hưởng gì?"
        ],
        reveal: `
          <p>Một pipeline điển hình: stream copy-in cho batch i+1, stream compute cho batch i, stream copy-out cho batch i-1; event đánh dấu kernel xong để copy-out chờ. Cần pinned host memory để copy thật sự async.</p>
          <p>Dependency dễ bỏ sót: copy-out phải chờ <em>kernel của đúng batch</em>, không phải toàn bộ device; và tái sử dụng buffer phải chờ copy cũ xong.</p>
        `,
        source: "§2.5.2 — CUDA Streams; §2.5.3 — CUDA Events"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Khi nào CUDA Graphs đáng dùng?",
        body: `
          <p>Tìm hiểu stream capture/CUDA Graphs. Ghi lại:</p>
          <ol>
            <li>Một tình huống graph giúp giảm overhead rõ rệt.</li>
            <li>Một tình huống graph không giúp hoặc làm phức tạp thêm.</li>
          </ol>
        `,
        queries: [
          {
            label: "CUDA Graphs stream capture",
            url: "https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html"
          },
          {
            label: "CUDA Graphs overhead benchmark",
            url: "https://www.google.com/search?q=CUDA+graphs+launch+overhead+benchmark"
          }
        ],
        placeholder: "Giúp khi: ...\nKhông giúp khi: ...",
        minChars: 30,
        hints: [
          "Chuỗi operation có lặp lại không?",
          "Kernel quá ngắn thì overhead launch chiếm bao nhiêu?",
          "Graph có cần thay đổi theo input mỗi lần không?"
        ],
        reveal: `
          <p>Graph đáng dùng khi cùng một DAG operation được lặp lại nhiều lần và overhead CPU launch đáng kể (nhiều kernel ngắn, pipeline cố định). Nó không giúp nhiều nếu graph phải thay đổi liên tục hoặc chỉ có một kernel dài.</p>
        `,
        source: "§2.5.9.2 — Introduction to CUDA Graphs"
      }
    ]
  },
  {
    id: "2-6",
    number: "2.6",
    title: "Bộ nhớ hợp nhất và hệ thống",
    short: "UVA, UM, ATS/HMM",
    time: "90 phút",
    reference: "../2-6-memory/index.html",
    driving: "Dữ liệu nên sống ở đâu — và ai trả giá cho việc di chuyển?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Chạy tốt trên Linux, hành xử lạ trên Windows",
        body: `
          <p>Cùng một ứng dụng dùng <code>cudaMallocManaged</code> chạy ổn trên Linux nhưng chậm và có lúc cho kết quả sai trên Windows. Bạn sẽ kiểm tra gì đầu tiên?</p>
        `,
        placeholder: "Mình nghi... vì...",
        minChars: 25,
        hints: [
          "Windows có full unified memory không?",
          "CPU có được truy cập managed memory khi GPU đang chạy?",
          "Có oversubscription không?"
        ],
        reveal: `
          <p>Windows/WSL dùng mô hình <strong>limited unified memory</strong>: managed memory được cấp phát ở CPU trước, migrate thô hơn, CPU không được truy cập khi GPU active, và không cho oversubscription. Code giả định full UM của Linux sẽ sai trên Windows.</p>
        `,
        source: "§2.6.2.3 — Limited Unified Memory Support"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Ba attribute, một mô hình",
        body: `
          <p>Bạn query được:</p>
          <ul>
            <li><code>ConcurrentManagedAccess = 1</code></li>
            <li><code>PageableMemoryAccess = 1</code></li>
            <li><code>PageableMemoryAccessUsesHostPageTables = 0</code></li>
          </ul>
          <p>Đây là mô hình unified memory nào? Hệ quả thực tế là gì?</p>
        `,
        placeholder: "Mình đoán... vì...",
        minChars: 20,
        hints: [
          "Full UM hay limited?",
          "Mọi system memory có phải UM không?",
          "Coherence do hardware hay software?"
        ],
        reveal: `
          <p>Đây là <strong>full UM cho mọi allocation với software coherence</strong> — điển hình là HMM trên Linux. Mọi system memory là UM, nhưng coherence do phần mềm (page fault/migration), không phải ATS phần cứng.</p>
          <p>Hệ quả: tiện, oversubscription được, nhưng chi phí migrate/page fault có thể cao hơn ATS.</p>
        `,
        source: "§2.6.2.1 — Unified Memory Paradigms"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Mapped memory vs unified memory",
        body: `
          <p>Chọn phát biểu đúng nhất về mapped memory.</p>
        `,
        options: [
          {
            text: "Dữ liệu được migrate sang GPU trước khi kernel chạy.",
            correct: false,
            explain: "Mapped memory vẫn nằm trong host memory; không migrate như unified memory."
          },
          {
            text: "Mọi truy cập từ GPU đi qua PCIe/NVLink, nên latency cao hơn device memory.",
            correct: true,
            explain: "Đúng. Mapped memory phù hợp cho dữ liệu nhỏ/streaming, không phải toàn bộ nhu cầu của kernel."
          },
          {
            text: "Atomic trên mapped memory luôn atomic từ góc nhìn của host và GPU khác.",
            correct: false,
            explain: "Không. Atomic trên mapped host memory không được bảo đảm atomic xuyên host/GPU."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Mapped memory nằm ở đâu?",
          "Có migrate không?",
          "Chi phí truy cập đến từ đâu?"
        ],
        reveal: `
          <p>Mapped memory giữ dữ liệu trong host memory và cho GPU truy cập qua interconnect. Nó không thay thế device memory cho workload lớn; atomic cũng có giới hạn.</p>
        `,
        source: "§2.6.3.1 — Mapped Memory"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Unified memory là một vùng nhớ vật lý duy nhất”",
        claim: "Unified memory nghĩa là CPU và GPU dùng chung một vùng DRAM vật lý, nên không có chuyện migrate dữ liệu.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và viết lý do. Phân biệt rõ <em>không gian địa chỉ</em> và <em>vị trí vật lý</em>.</p>
        `,
        placeholder: "Mình nghĩ... vì...",
        minChars: 25,
        hints: [
          "UVA là gì?",
          "Managed memory nằm ở đâu khi được first-touch?",
          "Migration xảy ra khi nào?"
        ],
        reveal: `
          <p>Sai. Unified memory là một <strong>mô hình quản lý</strong> trên unified virtual address space, không phải một DRAM vật lý dùng chung. Dữ liệu có thể nằm ở CPU hoặc GPU và được migrate theo page/cache line; ATS có thể giảm migration nhưng không biến mọi thứ thành một vùng nhớ vật lý.</p>
        `,
        source: "§2.6.1 — Unified Virtual Address Space; §2.6.2"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "20 GB dữ liệu trên GPU 16 GB",
        body: `
          <p>Bạn có dataset 20 GB, GPU 16 GB, và cần xử lý theo batch. Chọn chiến lược bộ nhớ:</p>
          <ol>
            <li>Explicit memory, unified memory, hay hybrid?</li>
            <li>Khi nào dùng prefetch/advise?</li>
            <li>Điều gì quyết định hiệu năng thực tế?</li>
          </ol>
        `,
        placeholder: "Chiến lược...\nPrefetch...\nRủi ro...",
        minChars: 40,
        hints: [
          "Có cần oversubscription không?",
          "Batch nào sẽ dùng tiếp theo?",
          "Pinned memory có giúp copy không?"
        ],
        reveal: `
          <p>Không có một đáp án. Nếu workload theo batch rõ ràng, explicit double-buffering + pinned memory + prefetch thường dễ kiểm soát. Unified memory có thể giúp prototype/oversubscription nhưng chi phí migrate khó đoán.</p>
          <p>Hiệu năng phụ thuộc kích thước batch, tần suất tái sử dụng, interconnect, và việc bạn có overlap copy với compute hay không.</p>
        `,
        source: "§2.6.4 — Summary; §2.6.2.4 — Memory Advise and Prefetch"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "HMM và ATS khác nhau ở đâu?",
        body: `
          <p>Tìm một nguồn giải thích HMM hoặc ATS. Ghi lại:</p>
          <ol>
            <li>Một điều kiện hệ thống (OS/kernel/interconnect).</li>
            <li>Một khác biệt về cơ chế coherence.</li>
          </ol>
        `,
        queries: [
          {
            label: "CUDA HMM heterogeneous memory management",
            url: "https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html"
          },
          {
            label: "NVIDIA ATS NVLink C2C coherence",
            url: "https://www.google.com/search?q=NVIDIA+ATS+NVLink+C2C+unified+memory"
          }
        ],
        placeholder: "Điều kiện: ...\nKhác biệt: ...",
        minChars: 30,
        hints: [
          "HMM cần kernel Linux nào?",
          "ATS gắn với interconnect nào?",
          "Cái nào dùng page table của host?"
        ],
        reveal: `
          <p>HMM là cơ chế phần mềm trên Linux (kernel mới), dùng page fault/migration; ATS là phần cứng trên NVLink C2C (Grace), dùng host page tables và có thể truy cập managed memory không cần migrate. ATS đầy đủ hơn và tắt HMM khi có mặt.</p>
        `,
        source: "§2.6.2.2 — Full Unified Memory Feature Support"
      }
    ]
  },
  {
    id: "2-7",
    number: "2.7",
    title: "NVCC và công cụ biên dịch",
    short: "PTX, cubin, fatbin",
    time: "90 phút",
    reference: "../2-7-nvcc/index.html",
    driving: "Làm sao phát hành một binary chạy được trên GPU hiện tại và cả GPU ba năm sau?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Binary build cho RTX 30 không chạy trên H100",
        body: `
          <p>Một thư viện build bằng <code>-arch=sm_86</code> chạy tốt trên RTX 30 series nhưng báo lỗi “no kernel image is available” trên H100.</p>
          <p>Bạn sẽ kiểm tra gì đầu tiên? Viết 2 giả thuyết.</p>
        `,
        placeholder: "Mình nghi... vì...",
        minChars: 20,
        hints: [
          "8.6 và 9.0 khác major hay minor?",
          "Binary có chứa PTX không?",
          "Driver có thể JIT từ PTX không?"
        ],
        reveal: `
          <p>H100 là CC 9.0, khác major với 8.6. Cubin <code>sm_86</code> không tương thích nhị phân với 9.0. Nếu binary chỉ có cubin và không có PTX, driver không có gì để JIT → lỗi.</p>
          <p>Giải pháp: nhúng thêm PTX (compute_86 hoặc cao hơn) hoặc build thêm cubin cho 9.0/9.x.</p>
        `,
        source: "§2.7.3.1 — NVCC PTX and Cubin Generation"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Ba cách build, ba kết quả",
        body: `
          <p>Với cùng một file, ba lệnh:</p>
          <ul>
            <li><code>nvcc -arch=native</code></li>
            <li><code>nvcc -arch=compute_90</code></li>
            <li><code>nvcc -arch=sm_90</code></li>
          </ul>
          <p>Lệnh nào sinh PTX, lệnh nào sinh cubin, lệnh nào chỉ chạy trên GPU hiện tại? Dự đoán trước.</p>
        `,
        placeholder: "native: ...\ncompute_90: ...\nsm_90: ...",
        minChars: 25,
        hints: [
          "native có biết GPU hiện tại không?",
          "compute_ là virtual architecture hay real?",
          "sm_ là real architecture hay virtual?"
        ],
        reveal: `
          <p><code>native</code>: chỉ cubin cho GPU hiện tại, không PTX → không forward compatible. <code>compute_90</code>: chỉ PTX → JIT khi chạy, forward compatible. <code>sm_90</code>: PTX + cubin → chạy native trên 9.0, JIT cho GPU mới hơn (nếu PTX còn).</p>
        `,
        source: "§2.7.3.1 — NVCC PTX and Cubin Generation"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Separate compilation cần gì?",
        body: `
          <p>Bạn tách device function sang file khác và link. Cần điều kiện nào?</p>
        `,
        options: [
          {
            text: "Chỉ cần thêm -O3, NVCC tự link device code.",
            correct: false,
            explain: "Không. Mặc định NVCC là whole-program; cần relocatable device code."
          },
          {
            text: "Cần -dc hoặc -rdc=true, và khai báo extern cho device symbol ở compilation unit khác.",
            correct: true,
            explain: "Đúng. -dc/-rdc=true cho phép link device code; extern cho biến/hàm cần chia sẻ."
          },
          {
            text: "Chỉ cần #include file .cu vào file chính.",
            correct: false,
            explain: "Cách đó là gộp source, không phải separate compilation; có thể phình build và lộ implementation."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Mặc định NVCC biên dịch whole-program hay separate?",
          "-dc là viết tắt của gì?",
          "Biến device chia sẻ giữa các file cần gì?"
        ],
        reveal: `
          <p>Separate compilation cần <code>-dc</code> (alias của <code>-rdc=true</code>) và quy tắc <code>extern</code> cho device symbol. Từ CUDA 13, một số symbol có internal linkage mặc định — đọc kỹ khi link.</p>
        `,
        source: "§2.7.3.3 — Separate Compilation of GPU Code"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Cứ -arch=all là an toàn và tối ưu”",
        claim: "Build với -arch=all là cách tốt nhất: binary chạy được mọi GPU và luôn tối ưu.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường. Nêu một chi phí của <code>-arch=all</code> và một lý do nó không thay thế việc chọn target.</p>
        `,
        placeholder: "Mình nghĩ... vì...",
        minChars: 25,
        hints: [
          "Binary to hơn thì ảnh hưởng gì?",
          "Build lâu hơn bao nhiêu?",
          "Có cần tối ưu cho GPU không phổ biến không?"
        ],
        reveal: `
          <p><code>-arch=all</code> tăng kích thước fatbin và thời gian build; không có nghĩa mọi kernel đều được tối ưu cho GPU mục tiêu. Bạn vẫn phải chọn target phổ biến + PTX cho tương lai, và đo trên GPU thật.</p>
        `,
        source: "§2.7.3.1 — NVCC PTX and Cubin Generation"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Chọn gencode cho thư viện",
        body: `
          <p>Bạn phát hành thư viện cần chạy trên A100 (8.0), H100 (9.0), RTX 40 (8.9), RTX 50 (12.0) và GPU tương lai. Thiết kế bộ <code>-gencode</code>.</p>
          <p>Nêu target cubin, target PTX, và lý do.</p>
        `,
        placeholder: "Cubin: ...\nPTX: ...\nLý do: ...",
        minChars: 40,
        hints: [
          "Cubin cho từng major hay từng minor?",
          "PTX nên chọn compute_ nào?",
          "Có thể bỏ target nào để giảm size?"
        ],
        reveal: `
          <p>Một chiến lược: cubin cho 8.0, 8.9, 9.0, 12.0; PTX cho compute_90 hoặc compute_120 (mới nhất) để JIT trên GPU tương lai. Cân bằng kích thước và độ phủ; kiểm tra PTX target có JIT được trên kiến trúc mới hay không.</p>
          <p>Đây là trade-off, không phải công thức cố định. Đo thời gian load và kích thước binary.</p>
        `,
        source: "§2.7.3.1 — NVCC PTX and Cubin Generation"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Một flag, một hệ quả",
        body: `
          <p>Tìm tài liệu NVCC cho một flag trong các flag sau: <code>-lineinfo</code>, <code>-G</code>, <code>-dlto</code>, <code>--compress-mode</code>. Ghi lại:</p>
          <ol>
            <li>Flag dùng để làm gì.</li>
            <li>Một hệ quả về hiệu năng/kích thước/thời gian build.</li>
            <li>Khi nào bạn sẽ dùng nó.</li>
          </ol>
        `,
        queries: [
          {
            label: "NVCC user manual options",
            url: "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/"
          },
          {
            label: "NVCC -lineinfo -G -dlto",
            url: "https://www.google.com/search?q=nvcc+-lineinfo+-G+-dlto+options"
          }
        ],
        placeholder: "Flag: ...\nTác dụng: ...\nHệ quả: ...",
        minChars: 30,
        hints: [
          "Debug flag nào chặn optimization?",
          "LTO ảnh hưởng thời gian build thế nào?",
          "Nén fatbin đánh đổi gì?"
        ],
        reveal: `
          <p>Ví dụ: <code>-lineinfo</code> thêm thông tin dòng cho profiler, không ảnh hưởng hiệu năng đáng kể; <code>-G</code> debug device, chặn optimization; <code>-dlto</code> bật LTO, tăng thời gian build; <code>--compress-mode=size</code> giảm kích thước nhưng có thể tăng thời gian giải nén.</p>
        `,
        source: "§2.7.4 — Common Compiler Options"
      }
    ]
  }
];
