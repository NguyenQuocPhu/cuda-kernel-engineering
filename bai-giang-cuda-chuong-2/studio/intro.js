/* Hai module nhập môn, đứng trước toàn bộ Chương 2. */

window.CUDA_INTRO = [
  {
    id: "1-2",
    number: "1.2",
    track: "foundation",
    title: "Mô hình lập trình CUDA",
    short: "Thread, block, grid, warp",
    time: "90 phút",
    reference: "../1-2-programming-model/index.html",
    referenceLabel: "Đọc bài 1.2",
    driving: "Làm sao chia một bài toán thành hàng triệu thread — mà không cần biết trước GPU có bao nhiêu SM?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "1 tỷ phần tử, GPU có 100 SM",
        body: `
          <p>Bạn có một mảng 1 tỷ phần tử và một GPU khoảng 100 SM. Bạn không biết chính xác mỗi SM chứa được bao nhiêu block.</p>
          <p>Bạn sẽ chia việc theo <strong>thread, block hay grid</strong>? Viết 3 câu hỏi bạn cần trả lời trước khi chọn.</p>
        `,
        placeholder: "Mình sẽ chia... vì... Câu hỏi...",
        minChars: 25,
        hints: [
          "Cái gì chạy trên một SM?",
          "Cái gì độc lập và có thể chạy bất kỳ thứ tự?",
          "Làm sao để GPU tự lo số SM?"
        ],
        reveal: `
          <p>Chia dữ liệu thành các **block độc lập**; mỗi block chứa nhiều thread. Grid có thể có hàng triệu block; GPU tự gán block vào SM. Bạn không cần biết số SM để viết đúng — chỉ cần đảm bảo các block không phụ thuộc thứ tự.</p>
          <p>Ba câu hỏi: dữ liệu có độc lập theo block không? mỗi thread xử lý phần tử nào? biên xử lý ra sao?</p>
        `,
        source: "§1.2.2.1 — Thread Blocks and Grids"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Kernel code chạy bao nhiêu lần?",
        body: `
          <p>Một kernel được launch với 1.000 block, mỗi block 256 thread.</p>
          <p>Đoạn code trong kernel được thực thi bao nhiêu lần? Mỗi thread có state riêng không? Dự đoán trước.</p>
        `,
        placeholder: "Mình đoán... vì...",
        minChars: 15,
        hints: [
          "Có bao nhiêu thread tổng cộng?",
          "Mỗi thread có register/PC riêng?",
          "Các thread có chia sẻ cùng code?"
        ],
        reveal: `
          <p>Có <strong>1.000 × 256 = 256.000 thread</strong>, mỗi thread chạy kernel code một lần với state riêng (register, local memory). Chúng chia sẻ cùng code và có thể chia sẻ dữ liệu qua shared memory trong block.</p>
          <p>Vì vậy “kernel” không chạy một lần; nó là một chương trình được nhiều thread thực thi.</p>
        `,
        source: "§1.2.1 — Heterogeneous Systems; §1.2.2.1"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Block A có thể đọc kết quả block B?",
        body: `
          <p>Hai block A và B nằm trong cùng một grid. A ghi một giá trị vào global memory; B muốn đọc giá trị đó.</p>
          <p>Điều nào đúng?</p>
        `,
        options: [
          {
            text: "Được, miễn là A chạy trước B.",
            correct: false,
            explain: "Không có bảo đảm A chạy trước B; scheduler có thể chạy B trước hoặc đồng thời."
          },
          {
            text: "Được, nếu dùng __syncthreads() giữa hai block.",
            correct: false,
            explain: "__syncthreads() chỉ đồng bộ trong một block, không đồng bộ giữa các block."
          },
          {
            text: "Không có bảo đảm; thuật toán phải độc lập thứ tự block hoặc tách thành nhiều kernel.",
            correct: true,
            explain: "Đúng. Đây là quy tắc cốt lõi: block phải chạy được theo bất kỳ thứ tự nào."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Scheduler có bảo đảm thứ tự block?",
          "__syncthreads có phạm vi gì?",
          "Nếu cần barrier toàn grid, làm sao?"
        ],
        reveal: `
          <p>Không có bảo đảm thứ tự giữa các block. Nếu cần một pha hoàn tất trước pha sau, hãy tách thành **nhiều kernel launch** (mỗi launch là một barrier toàn grid) hoặc dùng cơ chế phù hợp như cluster/cooperative groups trong phạm vi cho phép.</p>
        `,
        source: "§1.2.2.1 — Thread Blocks and Grids"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Cứ 1024 thread/block là nhanh nhất”",
        claim: "Block càng nhiều thread càng tốt; cứ dùng 1024 thread/block là kernel sẽ nhanh nhất.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường. Nêu một giới hạn phần cứng và một hệ quả về warp/occupancy.</p>
        `,
        placeholder: "Mình nghĩ... vì... Giới hạn...",
        minChars: 25,
        hints: [
          "Register/shared memory của block?",
          "Bao nhiêu warp trong block 1024?",
          "Có bao nhiêu block resident trên SM?"
        ],
        reveal: `
          <p>Block 1024 thread = 32 warp; nó cần register/shared memory tương ứng. Nếu tài nguyên không đủ, số block resident giảm, occupancy giảm. Block nhỏ hơn có thể linh hoạt hơn. Không có con số “luôn nhanh”; phải đo.</p>
        `,
        source: "§1.2.2.2 — Warps and SIMT"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Map ảnh 4096×4096 sang grid/block",
        body: `
          <p>Viết ánh xạ cho kernel xử lý từng pixel của ảnh 4096×4096. Chọn block 2D, tính index, xử lý biên.</p>
          <p>Nêu một lý do chọn block size và một chỗ dễ sai.</p>
        `,
        placeholder: "Block...\nIndex...\nBiên...",
        minChars: 35,
        hints: [
          "16×16 = 256 thread; 32×8 cũng 256.",
          "x nhanh nhất trong warp.",
          "Ảnh không chia hết block?"
        ],
        reveal: `
          <p>Một lựa chọn: block 16×16 hoặc 32×8; grid = ceil(width/block.x) × ceil(height/block.y). Mỗi thread tính col/row, kiểm tra <code>col &lt; width</code> và <code>row &lt; height</code>. Chỗ dễ sai: nhầm thứ tự x/y khi tính index, hoặc quên biên.</p>
        `,
        source: "§1.2.2.1 — Thread Blocks and Grids"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Thread hierarchy theo tài liệu NVIDIA",
        body: `
          <p>Tìm một hình/đoạn trong tài liệu NVIDIA mô tả thread → block → grid hoặc warp. Ghi lại:</p>
          <ol>
            <li>Nguồn.</li>
            <li>Một điều bạn thấy khác với trực giác ban đầu.</li>
            <li>Một câu hỏi mới.</li>
          </ol>
        `,
        queries: [
          {
            label: "NVIDIA CUDA programming model threads blocks grids",
            url: "https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html"
          },
          {
            label: "CUDA warp SIMT explanation",
            url: "https://www.google.com/search?q=CUDA+warp+SIMT+explained"
          }
        ],
        placeholder: "Nguồn...\nKhác trực giác...\nCâu hỏi...",
        minChars: 30,
        hints: [
          "Tìm cả tài liệu chính thức và bài giảng.",
          "Chú ý warp 32 lane.",
          "So sánh với CPU thread."
        ],
        reveal: `
          <p>Không có đáp án cố định. Một điểm thường gây ngạc nhiên: block không chạy tuần tự; warp là đơn vị thực thi; block size không nhất thiết càng lớn càng tốt. Hãy giữ câu hỏi của bạn cho phần sau.</p>
        `,
        source: "§1.2 — Programming Model"
      }
    ]
  },
  {
    id: "1-3",
    number: "1.3",
    track: "foundation",
    title: "Nền tảng CUDA",
    short: "CC, PTX, cubin, JIT",
    time: "75 phút",
    reference: "../../bai-giang-cuda-platform/index.html",
    referenceLabel: "Đọc bài 1.3",
    driving: "Một binary CUDA thực sự chứa gì — và vì sao nó chạy được trên GPU này mà không chạy trên GPU khác?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Binary sm_86 không chạy trên H100",
        body: `
          <p>Một thư viện build cho RTX 30 (sm_86) báo lỗi “no kernel image is available” trên H100 (sm_90).</p>
          <p>Bạn sẽ kiểm tra gì: driver, PTX, cubin, hay compute capability? Viết lý do.</p>
        `,
        placeholder: "Mình sẽ kiểm tra... vì...",
        minChars: 20,
        hints: [
          "8.6 và 9.0 khác major hay minor?",
          "Binary có PTX dự phòng?",
          "Driver JIT từ đâu?"
        ],
        reveal: `
          <p>8.6 và 9.0 khác major → cubin không tương thích. Nếu fatbin chỉ có cubin sm_86, không có PTX, driver không có gì để JIT. Giải pháp: nhúng PTX hoặc build thêm cubin 9.x.</p>
        `,
        source: "§1.3.4 — Cubins and Fatbins"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "compute_90, sm_90 và native",
        body: `
          <p>Ba lệnh: <code>-arch=compute_90</code>, <code>-arch=sm_90</code>, <code>-arch=native</code>.</p>
          <p>Cái nào sinh PTX, cái nào sinh cubin, cái nào không forward-compatible? Dự đoán.</p>
        `,
        placeholder: "compute_90...\nsm_90...\nnative...",
        minChars: 20,
        hints: [
          "compute_ là virtual architecture.",
          "sm_ là real architecture.",
          "native dùng GPU hiện tại."
        ],
        reveal: `
          <p><code>compute_90</code>: chỉ PTX → JIT, forward-compatible. <code>sm_90</code>: PTX + cubin → chạy native trên 9.0. <code>native</code>: chỉ cubin cho GPU hiện tại, không PTX → không forward-compatible.</p>
        `,
        source: "§1.3.4.2 — PTX Compatibility"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "PTX và cubin khác nhau thế nào?",
        body: `
          <p>Chọn phát biểu đúng nhất.</p>
        `,
        options: [
          {
            text: "PTX là binary cho một SM cụ thể; cubin là hợp ngữ ảo.",
            correct: false,
            explain: "Ngược lại: PTX là ISA ảo; cubin là binary cho SM cụ thể."
          },
          {
            text: "PTX là ISA ảo có thể JIT; cubin là binary cho một SM cụ thể.",
            correct: true,
            explain: "Đúng. Fatbin có thể chứa cả hai cho nhiều kiến trúc."
          },
          {
            text: "Cả hai đều là JavaScript bytecode.",
            correct: false,
            explain: "Không liên quan."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Cái nào driver JIT?",
          "Cái nào gắn với sm_XX?",
          "Fatbin chứa gì?"
        ],
        reveal: `
          <p>PTX = virtual ISA, được driver JIT sang binary của GPU đích; cubin = binary đã biên dịch cho một SM version. Fatbin đóng gói nhiều cubin/PTX để một binary hỗ trợ nhiều GPU.</p>
        `,
        source: "§1.3.3 — PTX; §1.3.4 — Cubins and Fatbins"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Cài Toolkit mới là chạy được mọi GPU”",
        claim: "Chỉ cần cài CUDA Toolkit mới nhất là mọi binary CUDA sẽ chạy trên mọi GPU NVIDIA.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường. Phân biệt driver, toolkit và kiến trúc binary.</p>
        `,
        placeholder: "Mình nghĩ... vì...",
        minChars: 25,
        hints: [
          "Toolkit và driver là một sản phẩm?",
          "Cubin có tương thích khác major?",
          "PTX JIT cần gì?"
        ],
        reveal: `
          <p>Sai. Toolkit là bộ công cụ; driver là nền tảng chạy. Binary cubin vẫn bị giới hạn bởi kiến trúc; PTX JIT cần driver hỗ trợ. Cài Toolkit mới không thay đổi điều đó.</p>
        `,
        source: "§1.3.2 — CUDA Toolkit and NVIDIA Driver"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Phát hành cho RTX 40, RTX 50 và GPU tương lai",
        body: `
          <p>Bạn phát hành thư viện cho RTX 40 (8.9), RTX 50 (12.0) và GPU tương lai. Chọn cubin/PTX.</p>
          <p>Nêu trade-off kích thước binary và độ phủ.</p>
        `,
        placeholder: "Cubin...\nPTX...\nTrade-off...",
        minChars: 30,
        hints: [
          "Cubin cho 8.9 và 12.0.",
          "PTX compute_120 cho tương lai?",
          "Có cần mọi minor?"
        ],
        reveal: `
          <p>Một chiến lược: cubin sm_89 + sm_120; PTX compute_120 (hoặc mới nhất) để JIT trên GPU tương lai. Binary to hơn, build lâu hơn, nhưng cân bằng độ phủ và hiệu năng. Luôn kiểm tra PTX target có JIT được trên kiến trúc mới.</p>
        `,
        source: "§1.3.4.2 — PTX Compatibility"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Bảng Compute Capability",
        body: `
          <p>Tìm bảng Compute Capability của NVIDIA. Ghi lại:</p>
          <ol>
            <li>CC của GPU bạn đang dùng (hoặc muốn dùng).</li>
            <li>Một GPU khác cùng major nhưng khác minor.</li>
            <li>Một cặp GPU khác major.</li>
          </ol>
        `,
        queries: [
          {
            label: "NVIDIA CUDA GPU compute capability",
            url: "https://developer.nvidia.com/cuda-gpus"
          },
          {
            label: "CUDA compute capability table",
            url: "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html"
          }
        ],
        placeholder: "GPU mình... CC...\nCùng major...\nKhác major...",
        minChars: 25,
        hints: [
          "X.Y: X major, Y minor.",
          "RTX 40 = 8.9; RTX 50 = 12.0?",
          "H100 = 9.0."
        ],
        reveal: `
          <p>Ví dụ: RTX 4090 = 8.9; RTX 5090 = 12.0; H100 = 9.0. Cùng major 8.6/8.9 có thể tương thích nhị phân (minor ≥); khác major thì không.</p>
        `,
        source: "§1.3.1 — Compute Capability"
      }
    ]
  }
];
