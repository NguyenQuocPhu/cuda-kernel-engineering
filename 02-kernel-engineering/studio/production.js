/* Track Thực chiến: inference & serving trên một GPU RTX.
   Production Lens được gắn vào cuối các bài nền tảng.
   Production Lab + Capstone là các bài mới trong Studio. */

window.CUDA_LENSES = {
  "1-2": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "model.generate() tạo ra bao nhiêu thread?",
    body: `
      <p>Bạn gọi <code>model.generate()</code>. GPU chạy nhiều kernel: embedding, attention, GEMM, softmax, sampling.</p>
      <p>Mỗi kernel có grid/block riêng. Bạn nghĩ có <strong>một thread cho mỗi token</strong>, hay mỗi phần tử dữ liệu? Viết dự đoán.</p>
    `,
    placeholder: "Mình nghĩ... vì...",
    minChars: 20,
    hints: [
      "GEMM/attention xử lý nhiều phần tử song song.",
      "Decode sinh từng token nhưng vẫn có nhiều kernel.",
      "Grid/block do kernel quyết định, không do token."
    ],
    reveal: `
      <p>Không có “một thread = một token”. Mỗi kernel ánh xạ grid/block theo dữ liệu và phép toán: GEMM theo tile, attention theo head/sequence, elementwise theo phần tử. Decode lặp nhiều kernel nhỏ cho mỗi token.</p>
      <p><a href="#p1">→ P1: bóc một lần generate()</a></p>
    `,
    source: "Production track · P1"
  },
  "1-3": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "Vì sao PyTorch có bản cu121, cu124?",
    body: `
      <p>Bạn cài PyTorch và thấy nhiều bản wheel: <code>cu121</code>, <code>cu124</code>, <code>cpu</code>. Cùng một phiên bản PyTorch nhưng khác CUDA runtime.</p>
      <p>Điều gì quyết định bản nào chạy được trên máy bạn? Viết 2 yếu tố.</p>
    `,
    placeholder: "Mình nghĩ... vì...",
    minChars: 20,
    hints: [
      "Driver hỗ trợ CUDA runtime nào?",
      "GPU compute capability?",
      "Wheel có kernel build sẵn?"
    ],
    reveal: `
      <p>Wheel được build với CUDA runtime/kernel cụ thể; driver phải đủ mới để chạy runtime đó. Ngoài ra GPU phải được kiến trúc trong wheel hỗ trợ. Đây là lý do “cài đúng PyTorch” không chỉ là <code>pip install torch</code>.</p>
      <p><a href="#p4">→ P4: build & vận hành serving</a></p>
    `,
    source: "Production track · P4"
  },
  "2-1": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "model.generate() chạm GPU ở đâu?",
    body: `
      <p>Bạn gọi <code>model.generate()</code>. GPU có chạy, nhưng bạn chỉ thấy token chậm — không biết lớp nào đang làm gì.</p>
      <p>Trước khi mở track Thực chiến, hãy viết <strong>ba lớp</strong> bạn nghĩ nằm giữa Python và GPU.</p>
    `,
    placeholder: "Mình nghĩ giữa generate() và GPU có...",
    minChars: 20,
    hints: [
      "Python gọi PyTorch hay gọi thẳng CUDA?",
      "Ai cung cấp GEMM/attention?",
      "Driver đóng vai trò gì?"
    ],
    reveal: `
      <p>Một đường đi điển hình: <em>Python → PyTorch/ATen → cuBLAS/cuDNN/FlashAttention → CUDA runtime → driver → GPU</em>. Mỗi lớp có thể là bottleneck hoặc nơi xảy ra lỗi.</p>
      <p><a href="#p1">→ Mở track Thực chiến: bóc một lần generate()</a></p>
    `,
    source: "Production track · P1"
  },
  "2-2": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "GPU 90% nhưng throughput vẫn thấp",
    body: `
      <p>Một server Python báo GPU utilization 90%, nhưng tokens/s thấp và p95 latency cao. Bạn sẽ nghi ngờ lớp nào: tokenizer, Python overhead, kernel, hay queue?</p>
      <p>Viết thứ tự kiểm tra và lý do.</p>
    `,
    placeholder: "Mình sẽ kiểm tra... vì...",
    minChars: 20,
    hints: [
      "GPU 90% có nghĩa là đang làm việc hữu ích?",
      "Tokenizer chạy trên CPU hay GPU?",
      "Có bao nhiêu request đang xếp hàng?"
    ],
    reveal: `
      <p>Utilization cao không đồng nghĩa hiệu quả: GPU có thể đang chờ memory, chạy kernel nhỏ, hoặc bị Python/tokenizer/queue làm nghẽn giữa các bước. Cần timeline và phân bố latency, không chỉ một con số.</p>
      <p><a href="#p2">→ Học cách đo TTFT/TPOT và tìm bottleneck</a></p>
    `,
    source: "Production track · P2"
  },
  "2-3": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "Decode batch 1, context 4k: GPU util 20%",
    body: `
      <p>Một mô hình chat đang decode với batch 1, context 4k. GPU utilization chỉ 20%. Đồng nghiệp nói “GPU đang lười”.</p>
      <p>Bạn nghĩ utilization thấp ở đây là bình thường hay bất thường? Vì sao?</p>
    `,
    placeholder: "Mình nghĩ... vì...",
    minChars: 20,
    hints: [
      "Decode sinh bao nhiêu token mỗi lần?",
      "Phép toán chính là GEMM lớn hay GEMV nhỏ?",
      "KV cache đọc bao nhiêu dữ liệu?"
    ],
    reveal: `
      <p>Decode thường <strong>memory-bound</strong>: mỗi token cần đọc weights + KV cache, trong khi phép toán ít. GPU utilization thấp có thể là bình thường; muốn tăng throughput phải batch hoặc tối ưu memory/KV, không chỉ “làm GPU chạy nhiều hơn”.</p>
      <p><a href="#p2">→ Đo decode đúng cách</a> · <a href="#p3">→ Tối ưu trên RTX</a></p>
    `,
    source: "Production track · P2/P3"
  },
  "2-4": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "Prefill GEMM 4096³ và tensor core",
    body: `
      <p>Khi xử lý prompt dài, GPU bận rộn với các GEMM lớn. Bạn được hỏi: nên tối ưu tile shape, tăng batch, hay đổi precision?</p>
      <p>Viết câu hỏi bạn cần trả lời trước khi chọn.</p>
    `,
    placeholder: "Mình cần biết... trước khi...",
    minChars: 20,
    hints: [
      "Prefill đang compute-bound hay memory-bound?",
      "Tensor core có đang được dùng?",
      "Tile shape có khớp phần cứng không?"
    ],
    reveal: `
      <p>Prefill thường <strong>compute-bound</strong>: GEMM lớn, attention song song. Tile/TMA/tensor core và precision có thể tạo khác biệt lớn. Nhưng phải xác nhận bottleneck trước; tối ưu mù có thể làm chậm.</p>
      <p><a href="#p3">→ Optimization ladder cho RTX</a></p>
    `,
    source: "Production track · P3"
  },
  "2-5": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "10 request, 1 GPU: thêm stream có cứu?",
    body: `
      <p>Một server nhận 10 request cùng lúc trên một GPU. Bạn thử tạo thêm CUDA stream cho mỗi request, nhưng throughput gần như không đổi.</p>
      <p>Vì sao? Bạn sẽ thay đổi ở lớp nào?</p>
    `,
    placeholder: "Mình nghĩ... vì...",
    minChars: 20,
    hints: [
      "10 request có được gom thành batch không?",
      "GPU có tài nguyên cho 10 mô hình chạy xen kẽ?",
      "Queue và scheduler nằm ở đâu?"
    ],
    reveal: `
      <p>Stream chỉ là hàng đợi thực thi; nó không tự gom request thành batch hay tăng tài nguyên. Với một GPU, throughput thường đến từ <strong>batching/scheduling</strong> và giảm overhead, không phải thêm stream vô hạn.</p>
      <p><a href="#p4">→ Serving & vận hành</a></p>
    `,
    source: "Production track · P4"
  },
  "2-6": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "KV cache 8 GB trên GPU 12 GB",
    body: `
      <p>Một mô hình 7B 4-bit vừa load, nhưng khi context dài, VRAM đầy và OOM. Bạn sẽ kiểm tra thành phần nào của bộ nhớ?</p>
    `,
    placeholder: "Mình sẽ kiểm tra... vì...",
    minChars: 20,
    hints: [
      "Weights chiếm bao nhiêu?",
      "KV cache tăng theo batch và sequence thế nào?",
      "Activation/temp buffer có đáng kể không?"
    ],
    reveal: `
      <p>VRAM = weights + KV cache + activation + framework/allocator. KV cache tăng theo batch × sequence × layers × KV heads; context dài có thể ăn nhiều hơn weights. Unified memory không phải vé miễn phí: vẫn có chi phí migrate và giới hạn.</p>
      <p><a href="#p3">→ Tính budget và chọn chiến lược</a></p>
    `,
    source: "Production track · P3"
  },
  "2-7": {
    id: "lens",
    type: "scenario",
    kicker: "PRODUCTION LENS",
    title: "Deploy RTX 4090 và H100: cùng binary?",
    body: `
      <p>Bạn build một binary/thư viện trên RTX 4090 và muốn chạy trên H100. Điều gì có thể sai? Bạn sẽ kiểm tra arch, PTX hay framework?</p>
    `,
    placeholder: "Mình nghĩ... vì...",
    minChars: 20,
    hints: [
      "RTX 4090 và H100 khác compute capability thế nào?",
      "Binary có PTX dự phòng không?",
      "Framework serving có build kernel riêng không?"
    ],
    reveal: `
      <p>RTX 4090 là CC 8.9; H100 là 9.0 — khác major. Cubin 8.9 không chạy trên 9.0; cần PTX/JIT hoặc build target 9.0. Các framework serving (vLLM/TensorRT-LLM) cũng có kernel và yêu cầu arch riêng, không chỉ “copy binary”.</p>
      <p><a href="#p4">→ Build & vận hành serving</a></p>
    `,
    source: "Production track · P4"
  }
};

window.CUDA_PRODUCTION = [
  {
    id: "p1",
    number: "P1",
    track: "production",
    title: "Từ model.generate() xuống GPU",
    short: "Bóc một lần generate",
    time: "90 phút",
    reference: "../capstone/README.md",
    referenceLabel: "Mở brief capstone",
    driving: "Một lần model.generate() đi qua bao nhiêu lớp trước khi chạm GPU — và lớp nào đang làm bạn chậm?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "20 tokens/s nhưng GPU chỉ 35%",
        body: `
          <p>Một chatbot chạy trên RTX. Người dùng thấy chậm. <code>nvidia-smi</code> báo GPU utilization khoảng 35%, VRAM 70%.</p>
          <p>Bạn sẽ đo hoặc kiểm tra gì <strong>trước khi</strong> kết luận “cần GPU mạnh hơn”? Viết 3 giả thuyết.</p>
        `,
        placeholder: "Mình sẽ đo... vì...",
        minChars: 25,
        hints: [
          "Người dùng chờ token đầu hay toàn bộ câu trả lời?",
          "Prefill và decode có cùng bottleneck không?",
          "Python/tokenizer/queue có nằm trong thời gian chờ không?"
        ],
        reveal: `
          <p>Utilization thấp không tự động là lỗi. Decode batch 1 thường memory-bound; phần lớn thời gian có thể là chờ memory hoặc Python/queue. Hãy tách <strong>TTFT</strong> (token đầu) và <strong>TPOT</strong> (mỗi token sau), rồi profile timeline.</p>
        `,
        source: "P1 · Inference stack"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Prefill và decode: ai compute-bound?",
        body: `
          <p>Prompt 2.000 token (prefill) và sinh 1 token tiếp theo (decode) là hai chế độ rất khác.</p>
          <p>Dự đoán: cái nào <strong>compute-bound</strong>, cái nào <strong>memory-bound</strong>? Vì sao?</p>
        `,
        placeholder: "Prefill... vì... Decode... vì...",
        minChars: 20,
        hints: [
          "Prefill xử lý bao nhiêu token cùng lúc?",
          "Decode đọc weights/KV cache cho bao nhiêu token?",
          "Phép toán nào có arithmetic intensity cao hơn?"
        ],
        reveal: `
          <p><strong>Prefill</strong> xử lý cả prompt song song, nhiều GEMM/attention lớn → thường compute-bound, quyết định TTFT. <strong>Decode</strong> sinh từng token, đọc weights + KV cache với ít phép toán → thường memory-bound, quyết định TPOT.</p>
          <p>Vì vậy cùng một mô hình có thể “nhanh” ở prefill nhưng “chậm” ở decode; tối ưu phải nhắm đúng chế độ.</p>
        `,
        source: "P1 · Prefill vs decode"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Thứ tự lớp nào đúng?",
        body: `
          <p>Chọn thứ tự gần đúng nhất của một lời gọi <code>model.generate()</code> trên GPU.</p>
        `,
        options: [
          {
            text: "Python → CUDA driver → PyTorch → GPU",
            correct: false,
            explain: "Driver nằm dưới CUDA runtime, không phải ngay dưới Python."
          },
          {
            text: "Python → PyTorch/ATen → cuBLAS/cuDNN/FlashAttention → CUDA runtime → driver → GPU",
            correct: true,
            explain: "Framework gọi thư viện kernel, thư viện gọi CUDA runtime, driver điều khiển GPU."
          },
          {
            text: "GPU → driver → Python → cuBLAS → PyTorch",
            correct: false,
            explain: "Đây là chiều ngược; ứng dụng gọi xuống, không phải GPU gọi lên Python."
          },
          {
            text: "Python → cuBLAS → PyTorch → driver → GPU",
            correct: false,
            explain: "PyTorch/ATen là lớp gọi thư viện, không nằm sau cuBLAS."
          }
        ],
        answerLabel: "Vì sao bạn chọn thứ tự đó?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Ai gọi ai: application, framework, library, runtime, driver?",
          "cuBLAS có gọi thẳng GPU không?",
          "PyTorch dispatcher nằm ở đâu?"
        ],
        reveal: `
          <div class="stack-map">
            <div class="stack-layer"><span>01</span><b>Application</b><p>HTTP/CLI, tokenizer, scheduler, gọi generate()</p></div>
            <div class="stack-layer"><span>02</span><b>PyTorch / ATen</b><p>nn.Module, dispatcher, autograd (tắt khi inference), tensor ops</p></div>
            <div class="stack-layer"><span>03</span><b>Kernel libraries</b><p>cuBLAS, cuDNN, SDPA/FlashAttention, custom kernels, NCCL (multi-GPU)</p></div>
            <div class="stack-layer"><span>04</span><b>CUDA runtime + driver</b><p>stream, memory, graph, JIT, context, driver</p></div>
            <div class="stack-layer"><span>05</span><b>GPU</b><p>SM, tensor core, register/shared memory, L2/HBM, copy engine</p></div>
          </div>
          <p>Mỗi lớp có một kiểu lỗi riêng: Python có GIL/overhead; PyTorch có dispatch/allocator; thư viện có kernel không hỗ trợ arch; runtime có sync/stream; GPU có memory/occupancy.</p>
        `,
        source: "P1 · Stack map"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“GPU 100% là đang hiệu quả”",
        claim: "Nếu GPU utilization đạt 100% thì mô hình chắc chắn đang được tối ưu tốt.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và viết một phản ví dụ. Gợi ý: utilization là gì, và nó bỏ qua điều gì?</p>
        `,
        placeholder: "Mình nghĩ... vì... Phản ví dụ...",
        minChars: 25,
        hints: [
          "Utilization đo thời gian SM bận hay công việc hữu ích?",
          "Memory-bound kernel có thể có util cao?",
          "MFU khác utilization thế nào?"
        ],
        reveal: `
          <p>Utilization chỉ nói GPU “có bận”; nó không nói đang dùng đúng đơn vị (tensor core, HBM) hay đạt bao nhiêu phần trăm FLOPs đỉnh. Một kernel memory-bound có thể có util cao nhưng MFU thấp; một kernel chờ memory có thể util thấp.</p>
          <p>Hãy đọc cùng lúc: TTFT/TPOT, SM/tensor utilization, HBM bandwidth, MFU và timeline.</p>
        `,
        source: "P1 · Metrics"
      },
      {
        id: "s5",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Một metric cho prefill, một metric cho decode",
        body: `
          <p>Tìm trong tài liệu PyTorch Profiler hoặc Nsight Systems một metric/timeline view giúp phân biệt prefill và decode. Ghi lại:</p>
          <ol>
            <li>Tên metric/view.</li>
            <li>Nó cho bạn thấy điều gì.</li>
            <li>Một cách dùng nó trong một lần profile thật.</li>
          </ol>
        `,
        queries: [
          {
            label: "PyTorch Profiler CUDA activities",
            url: "https://pytorch.org/docs/stable/profiler.html"
          },
          {
            label: "Nsight Systems inference timeline",
            url: "https://docs.nvidia.com/nsight-systems/"
          }
        ],
        placeholder: "Metric: ...\nCho thấy: ...\nCách dùng: ...",
        minChars: 30,
        hints: [
          "Tìm CUDA kernel time và memory bandwidth.",
          "Prefill và decode có tên kernel khác nhau.",
          "So sánh timeline CPU và GPU."
        ],
        reveal: `
          <p>Không có một metric duy nhất. Với prefill, xem GEMM/attention time và tensor core utilization; với decode, xem HBM traffic, KV cache đọc, và khoảng trống giữa các kernel. Nsight Systems cho timeline; PyTorch Profiler cho bảng kernel/CPU op.</p>
        `,
        source: "P1 · Profiling"
      }
    ]
  },
  {
    id: "p2",
    number: "P2",
    track: "production",
    title: "Đo lường inference",
    short: "TTFT, TPOT, p95",
    time: "90 phút",
    reference: "../capstone/README.md",
    referenceLabel: "Mở brief capstone",
    driving: "Làm sao biết một server LLM nhanh hay chậm — nếu chỉ nhìn tokens/s là chưa đủ?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "Benchmark 120 tokens/s nhưng người dùng vẫn phàn nàn",
        body: `
          <p>Một benchmark nội bộ báo 120 tokens/s. Người dùng vẫn thấy chat “lag”, nhất là lúc đông người.</p>
          <p>Bạn sẽ bổ sung metric nào vào báo cáo? Viết 3 metric và lý do.</p>
        `,
        placeholder: "Mình sẽ đo... vì...",
        minChars: 20,
        hints: [
          "Người dùng chờ gì trước khi thấy chữ đầu tiên?",
          "120 tokens/s là của một request hay cả hệ thống?",
          "p50 hay p95 mới phản ánh trải nghiệm?"
        ],
        reveal: `
          <p>Tối thiểu: <strong>TTFT</strong>, <strong>TPOT/ITL</strong>, <strong>throughput tổng</strong>, <strong>p50/p95</strong>, <strong>error rate</strong>, <strong>VRAM</strong>. Một con số tokens/s trung bình có thể che latency đuôi và trải nghiệm streaming.</p>
        `,
        source: "P2 · Metrics"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "Batch 1 → 8: throughput và latency",
        body: `
          <p>Cùng một GPU, cùng mô hình, tăng batch từ 1 lên 8 (mỗi request cùng độ dài).</p>
          <p>Dự đoán: throughput tổng, latency mỗi request, và VRAM thay đổi thế nào?</p>
        `,
        placeholder: "Throughput... Latency... VRAM...",
        minChars: 20,
        hints: [
          "Batch giúp dùng lại weights/KV như thế nào?",
          "Có phải request nào cũng xong cùng lúc?",
          "Queue và tail latency?"
        ],
        reveal: `
          <p>Batch lớn thường tăng <strong>throughput tổng</strong> (dùng lại weights, tận dụng GPU) nhưng tăng <strong>latency mỗi request</strong> và VRAM (KV cache × batch). Đây là trade-off cốt lõi của serving; continuous batching giảm nhược điểm bằng cách ghép request linh hoạt.</p>
        `,
        source: "P2 · Batching trade-off"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "TTFT và TPOT",
        body: `
          <p>Chọn định nghĩa đúng nhất.</p>
        `,
        options: [
          {
            text: "TTFT là tổng thời gian sinh cả câu; TPOT là thời gian nạp model.",
            correct: false,
            explain: "TTFT là thời gian đến token đầu; TPOT là thời gian mỗi token sau."
          },
          {
            text: "TTFT là thời gian đến token đầu; TPOT là thời gian trung bình cho mỗi token sau đó.",
            correct: true,
            explain: "TTFT chịu ảnh hưởng của prefill/queue; TPOT chịu ảnh hưởng của decode/memory."
          },
          {
            text: "TTFT và TPOT đều chỉ phụ thuộc vào số token đầu ra.",
            correct: false,
            explain: "Không. Chúng còn phụ thuộc prompt dài, batch, GPU, queue và kernel."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Token đầu tiên xuất hiện sau bước nào?",
          "Các token sau được sinh tuần tự ra sao?",
          "Prompt dài ảnh hưởng metric nào?"
        ],
        reveal: `
          <p><strong>TTFT</strong> = queue + prefill + token đầu; <strong>TPOT</strong> = thời gian trung bình giữa các token sau. Với chat streaming, TTFT quyết định cảm giác “phản hồi”, TPOT quyết định tốc độ đọc.</p>
        `,
        source: "P2 · Metrics"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“time.time() quanh generate() là đủ”",
        claim: "Chỉ cần đo time.time() trước và sau model.generate() là có benchmark đủ tốt để đưa ra quyết định production.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường và nêu ít nhất hai thứ bị bỏ sót hoặc bị đo sai.</p>
        `,
        placeholder: "Mình nghĩ... vì... Bỏ sót...",
        minChars: 25,
        hints: [
          "Warmup và JIT compile nằm ở đâu?",
          "GPU có bất đồng bộ không?",
          "Người dùng thấy token đầu hay token cuối?"
        ],
        reveal: `
          <p>Đo tổng thời gian generate là hữu ích cho throughput, nhưng bỏ qua warmup, queue, TTFT, p95, streaming, GPU sync và độ dài output khác nhau. Benchmark phải cố định workload, chạy nhiều lần, tách cold/warm và đo phân bố.</p>
        `,
        source: "P2 · Benchmarking"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Benchmark cho một chat app",
        body: `
          <p>Thiết kế một benchmark cho chat app nội bộ, 20 người dùng, trên một RTX. Nêu:</p>
          <ol>
            <li>Workload (prompt/output length, concurrency ramp).</li>
            <li>Metric và ngưỡng chấp nhận.</li>
            <li>Cách đo cold/warm và p95.</li>
            <li>Một thứ KHÔNG nên đo.</li>
          </ol>
        `,
        placeholder: "Workload...\nMetric...\nNgưỡng...\nKhông nên đo...",
        minChars: 45,
        hints: [
          "Chat thật có prompt ngắn/dài xen kẽ.",
          "Concurrency tăng dần đến khi vượt ngưỡng.",
          "Đừng chỉ đo một request."
        ],
        reveal: `
          <p>Một khung: warmup 3–5 request; đo 20–50 request ở concurrency 1/4/8; output cố định; metric TTFT p50/p95, TPOT p50/p95, tokens/s tổng, error, VRAM. Ngưỡng phụ thuộc UX (ví dụ TTFT < 1s, TPOT < 50ms). Không nên chỉ báo một con số trung bình của một request.</p>
        `,
        source: "P2 · Benchmark design"
      }
    ]
  },
  {
    id: "p3",
    number: "P3",
    track: "production",
    title: "Tối ưu trên một RTX",
    short: "VRAM, KV cache, precision",
    time: "120 phút",
    reference: "../capstone/README.md",
    referenceLabel: "Mở brief capstone",
    driving: "Với 8–24 GB VRAM, bạn tối ưu theo thứ tự nào — và mỗi bước đánh đổi gì?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "7B model OOM trên GPU 8 GB",
        body: `
          <p>Bạn muốn chạy một mô hình 7B trên RTX 8 GB. Load model đã OOM trước khi kịp sinh token.</p>
          <p>Liệt kê 4 hướng xử lý và nói mỗi hướng đánh đổi điều gì.</p>
        `,
        placeholder: "1) ... đánh đổi...\n2) ...",
        minChars: 30,
        hints: [
          "Có thể giảm precision?",
          "Có thể dùng model nhỏ hơn?",
          "Offload sang CPU ảnh hưởng gì?",
          "Context/batch có thể giảm?"
        ],
        reveal: `
          <p>Bốn hướng: model nhỏ hơn; quantization (8/4-bit); offload/device_map (chậm hơn); giảm context/batch. Không có bữa trưa miễn phí: 4-bit giảm VRAM nhưng có thể chậm/giảm chất lượng; offload giữ chạy được nhưng latency tăng mạnh.</p>
        `,
        source: "P3 · VRAM budget"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "VRAM đi đâu?",
        body: `
          <p>Một mô hình 7B, context 4k, batch 1, FP16. Ngoài weights, thứ gì chiếm VRAM?</p>
          <p>Viết công thức gần đúng cho KV cache và một thành phần dễ bị bỏ quên.</p>
        `,
        placeholder: "Weights... KV... Activations...",
        minChars: 25,
        hints: [
          "KV cache phụ thuộc layer, head, head_dim, sequence, batch.",
          "Activation và temp buffer?",
          "Allocator/fragmentation?"
        ],
        reveal: `
          <p>VRAM ≈ weights + KV cache + activation + workspace/allocator. KV cache gần đúng: <code>2 × layers × kv_heads × head_dim × seq × batch × bytes</code> (2 cho K và V). GQA giảm kv_heads; context dài và batch lớn làm KV tăng tuyến tính.</p>
        `,
        source: "P3 · KV cache"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "KV cache tăng theo gì?",
        body: `
          <p>Chọn phát biểu đúng nhất.</p>
        `,
        options: [
          {
            text: "Chỉ phụ thuộc số tham số của mô hình.",
            correct: false,
            explain: "Không. KV cache không phụ thuộc trực tiếp vào tổng tham số; nó phụ thuộc layer, KV heads, head_dim, sequence, batch và dtype."
          },
          {
            text: "Tăng theo batch, sequence length, số layer và kích thước KV head.",
            correct: true,
            explain: "Đây là lý do context dài/batch lớn làm VRAM tăng nhanh dù weights không đổi."
          },
          {
            text: "Chỉ tăng khi batch > 1; context không ảnh hưởng.",
            correct: false,
            explain: "Context dài ảnh hưởng trực tiếp; batch chỉ là một chiều."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Mỗi token cần lưu K và V cho mỗi layer.",
          "GQA/MQA thay đổi số KV head.",
          "Context dài gấp đôi thì KV thế nào?"
        ],
        reveal: `
          <p>KV cache tăng tuyến tính theo sequence và batch, và tỉ lệ với số layer × KV heads × head_dim. Vì vậy “model vừa VRAM” lúc load chưa chắc đủ khi context dài.</p>
        `,
        source: "P3 · KV cache"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“4-bit luôn nhanh hơn FP16”",
        claim: "Quantization 4-bit luôn làm inference nhanh hơn vì ít bit hơn và ít bộ nhớ hơn.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường, nêu một lợi ích và một rủi ro. Nghĩ đến dequantization và kernel support.</p>
        `,
        placeholder: "Mình nghĩ... vì... Rủi ro...",
        minChars: 25,
        hints: [
          "4-bit giảm memory, nhưng compute có nhanh hơn?",
          "Dequant overhead nằm ở đâu?",
          "Chất lượng/correctness?"
        ],
        reveal: `
          <p>4-bit chủ yếu giúp <strong>vừa VRAM</strong> và có thể tăng throughput nhờ đọc ít dữ liệu hơn, nhưng dequantization, kernel kém tối ưu hoặc batch nhỏ có thể làm nó không nhanh hơn FP16. Luôn đo trên model/GPU/workload thật và kiểm tra chất lượng.</p>
        `,
        source: "P3 · Quantization"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Optimization ladder cho RTX 4090",
        body: `
          <p>Bạn có RTX 4090 24 GB, Qwen2.5-7B, context 2k, chat. Thiết kế thứ tự tối ưu và metric cho từng bước.</p>
          <p>Đừng chỉ liệt kê; nói <strong>vì sao thứ tự đó</strong>.</p>
        `,
        placeholder: "Bước 1... metric...\nBước 2...",
        minChars: 40,
        hints: [
          "Đo baseline trước.",
          "KV cache/batching trước hay quantization trước?",
          "torch.compile/CUDA graphs giúp gì ở decode?",
          "Khi nào cần vLLM/TensorRT-LLM?"
        ],
        reveal: `
          <p>Một ladder hợp lý: baseline FP16 + đo; bật KV cache/attention tốt; thử batch/continuous batching; <code>torch.compile</code>/CUDA graphs; quantization nếu cần VRAM hoặc muốn thử; serving engine nếu cần throughput. Mỗi bước đo TTFT/TPOT/throughput/VRAM/chất lượng.</p>
        `,
        source: "P3 · Optimization ladder"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "vLLM, TensorRT-LLM hay Transformers?",
        body: `
          <p>Tìm hiểu nhanh ba lựa chọn serving. Ghi lại:</p>
          <ol>
            <li>Một điểm mạnh của mỗi lựa chọn.</li>
            <li>Một điều kiện để chạy trên RTX consumer.</li>
            <li>Khi nào bạn sẽ ở lại với Transformers.</li>
          </ol>
        `,
        queries: [
          {
            label: "vLLM documentation",
            url: "https://docs.vllm.ai/"
          },
          {
            label: "TensorRT-LLM documentation",
            url: "https://nvidia.github.io/TensorRT-LLM/"
          },
          {
            label: "bitsandbytes quantization",
            url: "https://huggingface.co/docs/bitsandbytes"
          }
        ],
        placeholder: "vLLM...\nTensorRT-LLM...\nTransformers...",
        minChars: 35,
        hints: [
          "Continuous batching/PagedAttention.",
          "Build engine và độ phức tạp.",
          "Độ tương thích GPU/arch."
        ],
        reveal: `
          <p>vLLM mạnh về continuous batching/PagedAttention và dễ thử; TensorRT-LLM tối ưu sâu nhưng build phức tạp và phụ thuộc arch; Transformers linh hoạt cho baseline/nghiên cứu nhưng không tối ưu serving bằng. Chọn theo mục tiêu, không theo “mới nhất”.</p>
        `,
        source: "P3 · Serving engines"
      }
    ]
  },
  {
    id: "p4",
    number: "P4",
    track: "production",
    title: "Serving & vận hành",
    short: "FastAPI, streaming, load test",
    time: "120 phút",
    reference: "../capstone/README.md",
    referenceLabel: "Mở brief capstone",
    driving: "Demo chạy được trên laptop, 10 người dùng thì sập. Cần gì để thành production?",
    stations: [
      {
        id: "s1",
        type: "scenario",
        kicker: "TÌNH HUỐNG",
        title: "10 người dùng, timeout hàng loạt",
        body: `
          <p>Một demo FastAPI chạy tốt với 1 request. Khi 10 người dùng đồng thời, request timeout, VRAM tăng dần, và một số request lỗi.</p>
          <p>Bạn sẽ kiểm tra gì trước: queue, batch, memory leak, worker, hay timeout?</p>
        `,
        placeholder: "Mình sẽ kiểm tra... vì...",
        minChars: 25,
        hints: [
          "Server chạy mấy worker?",
          "Mỗi request giữ bao nhiêu KV cache?",
          "Có giới hạn max_new_tokens/context không?",
          "Có backpressure hay queue không?"
        ],
        reveal: `
          <p>Ba nhóm nguyên nhân: <strong>quá tải/queue</strong> (không giới hạn concurrency), <strong>bộ nhớ</strong> (KV cache/context/batch tăng), và <strong>cấu hình process</strong> (nhiều worker cùng load model). Cần metrics và load test trước khi sửa.</p>
        `,
        source: "P4 · Serving failure modes"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "DỰ ĐOÁN",
        title: "uvicorn --workers 4 trên một GPU",
        body: `
          <p>Bạn chạy <code>uvicorn serve:app --workers 4</code> trên một GPU 12 GB để “tăng throughput”.</p>
          <p>Dự đoán: throughput, VRAM và latency thay đổi thế nào? Vì sao?</p>
        `,
        placeholder: "Mình đoán... vì...",
        minChars: 20,
        hints: [
          "Mỗi worker load model riêng?",
          "Một GPU có bao nhiêu VRAM?",
          "Các process tranh chấp GPU thế nào?"
        ],
        reveal: `
          <p>Thường tệ hơn: mỗi worker load một bản model, chiếm thêm VRAM, tranh chấp một GPU. Với một GPU, nên dùng <strong>một process</strong> + async/batching/queue; tăng worker chỉ hợp lý khi có nhiều GPU hoặc tác vụ CPU-heavy tách biệt.</p>
        `,
        source: "P4 · One GPU, one worker"
      },
      {
        id: "s3",
        type: "choice",
        kicker: "KIỂM CHỨNG",
        title: "Streaming hay JSON?",
        body: `
          <p>Chọn phát biểu đúng nhất cho chat app.</p>
        `,
        options: [
          {
            text: "JSON một lần luôn tốt hơn vì đơn giản.",
            correct: false,
            explain: "JSON phù hợp batch/non-chat, nhưng người dùng chat phải chờ hết câu."
          },
          {
            text: "SSE/streaming giảm cảm giác chờ vì token đầu đến sớm, dù tổng thời gian có thể không đổi.",
            correct: true,
            explain: "Streaming cải thiện TTFT cảm nhận, nhưng cần xử lý ngắt kết nối/backpressure."
          },
          {
            text: "Streaming luôn làm throughput GPU tăng.",
            correct: false,
            explain: "Không. Streaming thay đổi cách gửi kết quả, không tự tăng throughput."
          }
        ],
        answerLabel: "Vì sao?",
        placeholder: "Mình chọn... vì...",
        minChars: 15,
        hints: [
          "Người dùng chờ token đầu hay toàn bộ?",
          "Tổng thời gian có giảm?",
          "SSE phù hợp giao thức nào?"
        ],
        reveal: `
          <p>SSE/streaming cải thiện <strong>trải nghiệm chờ</strong> bằng token đầu sớm; nó không nhất thiết tăng throughput. Cần kèm timeout, ngắt kết nối, và không giữ tài nguyên vô hạn.</p>
        `,
        source: "P4 · Streaming"
      },
      {
        id: "s4",
        type: "critique",
        kicker: "PHẢN BIỆN",
        title: "“Tăng concurrency là tăng throughput”",
        claim: "Cứ tăng số request đồng thời là throughput GPU sẽ tăng tuyến tính, cho đến khi hết VRAM.",
        stances: ["Đồng ý", "Không đồng ý", "Còn tùy"],
        body: `
          <p>Chọn lập trường. Nêu một giới hạn vật lý và một giới hạn phần mềm.</p>
        `,
        placeholder: "Mình nghĩ... vì... Giới hạn...",
        minChars: 25,
        hints: [
          "GPU xử lý song song thế nào?",
          "Queue tăng latency ra sao?",
          "KV cache tăng theo concurrency?"
        ],
        reveal: `
          <p>Không tuyến tính: GPU có giới hạn compute/memory; queue làm latency tăng; KV cache tăng theo batch/concurrency. Quá một ngưỡng, throughput chững và p95 tệ đi. Batching thông minh + giới hạn tài nguyên quan trọng hơn “mở van”.</p>
        `,
        source: "P4 · Concurrency"
      },
      {
        id: "s5",
        type: "design",
        kicker: "THIẾT KẾ",
        title: "Serve Qwen 0.5B cho 20 người dùng",
        body: `
          <p>Thiết kế kiến trúc serving trên RTX 3060 12 GB cho 20 người dùng nội bộ. Nêu:</p>
          <ol>
            <li>Process/worker và queue.</li>
            <li>Streaming, timeout, max token/context.</li>
            <li>Health check và metric.</li>
            <li>Một điểm sẽ làm trước khi thêm GPU.</li>
          </ol>
        `,
        placeholder: "Worker...\nQueue...\nMetric...",
        minChars: 45,
        hints: [
          "Một GPU → một process hay nhiều?",
          "Có cần dynamic batching?",
          "Prometheus/health/VRAM?",
          "Warmup trước khi nhận traffic?"
        ],
        reveal: `
          <p>Một khung: một process GPU, async HTTP + queue có giới hạn, streaming SSE, timeout/max tokens, warmup, health/VRAM metrics, log request ID. Trước khi thêm GPU, thử batching/quantization/giảm context và đo p95. Kiến trúc tốt là kiến trúc đo được.</p>
        `,
        source: "P4 · Serving architecture"
      },
      {
        id: "s6",
        type: "search",
        kicker: "TÌM KIẾM",
        title: "Một metric vận hành, một dấu hiệu bất thường",
        body: `
          <p>Tìm một metric production cho LLM serving (ngoài tokens/s). Ghi lại:</p>
          <ol>
            <li>Metric và ý nghĩa.</li>
            <li>Một ngưỡng/dấu hiệu bất thường.</li>
            <li>Cách thu thập nó trên một GPU.</li>
          </ol>
        `,
        queries: [
          {
            label: "FastAPI StreamingResponse",
            url: "https://fastapi.tiangolo.com/advanced/custom-response/"
          },
          {
            label: "GPU metrics Prometheus DCGM",
            url: "https://docs.nvidia.com/datacenter/dcgm/latest/"
          }
        ],
        placeholder: "Metric: ...\nDấu hiệu: ...\nThu thập: ...",
        minChars: 30,
        hints: [
          "TTFT p95, error rate, queue depth, VRAM.",
          "GPU throttle/temperature?",
          "Request timeout/abort?"
        ],
        reveal: `
          <p>Ví dụ: TTFT p95, queue depth, error/timeout rate, VRAM, GPU temperature/throttle, tokens/s. Một metric tốt phải gắn với trải nghiệm hoặc tài nguyên; đừng chỉ nhìn utilization.</p>
        `,
        source: "P4 · Observability"
      }
    ]
  },
  {
    id: "capstone",
    number: "C1",
    track: "capstone",
    title: "Capstone: Serve a small LLM on RTX",
    short: "Dự án end-to-end",
    time: "4–6 giờ",
    reference: "../capstone/README.md",
    referenceLabel: "Mở brief capstone",
    driving: "Từ benchmark đến một endpoint chịu tải — bạn sẽ đo, tối ưu và bảo vệ quyết định của mình thế nào?",
    stations: [
      {
        id: "s1",
        type: "design",
        kicker: "PHASE 0 · CHỌN MỤC TIÊU",
        title: "Chọn model và mục tiêu cho GPU của bạn",
        body: `
          <p>Chọn một model vừa VRAM: Qwen2.5-0.5B-Instruct (8 GB), TinyLlama-1.1B (8 GB), hoặc Qwen2.5-1.5B/3B (12 GB+).</p>
          <p>Viết mục tiêu đo được: TTFT, TPOT, throughput, p95, VRAM. Dự đoán bottleneck trước khi chạy.</p>
          <p>Brief và script: <a href="../capstone/README.md">capstone/README.md</a>.</p>
        `,
        placeholder: "Model...\nMục tiêu...\nDự đoán bottleneck...",
        minChars: 35,
        hints: [
          "Chọn model vừa VRAM, không tham.",
          "Đặt ngưỡng theo trải nghiệm, không theo benchmark.",
          "Dự đoán prefill hay decode sẽ chậm."
        ],
        reveal: `
          <p>Một mục tiêu mẫu: Qwen2.5-0.5B, TTFT p95 < 1s, TPOT p95 < 50ms, 20 tokens/s/request, VRAM < 8GB. Đây là giả thuyết; bạn sẽ kiểm chứng.</p>
        `,
        source: "Capstone · Phase 0"
      },
      {
        id: "s2",
        type: "predict",
        kicker: "PHASE 1 · BASELINE",
        title: "Dự đoán trước khi chạy baseline",
        body: `
          <p>Trước khi chạy <code>python baseline.py</code>, dự đoán:</p>
          <ol>
            <li>TTFT lớn hơn hay TPOT lớn hơn?</li>
            <li>VRAM chiếm bao nhiêu?</li>
            <li>GPU utilization lúc decode cao hay thấp?</li>
          </ol>
          <p>Ghi dự đoán, rồi chạy và so sánh.</p>
        `,
        placeholder: "TTFT... TPOT... VRAM... Util...",
        minChars: 25,
        hints: [
          "Prompt ngắn hay dài?",
          "Model 0.5B/1.5B/7B?",
          "Decode batch 1."
        ],
        reveal: `
          <p>Không có con số chung. Điều quan trọng là bạn ghi dự đoán trước, rồi giải thích chênh lệch bằng prefill/decode, VRAM và overhead. Đó là kỹ năng production: giả thuyết → đo → sửa.</p>
        `,
        source: "Capstone · Phase 1"
      },
      {
        id: "s3",
        type: "design",
        kicker: "PHASE 1 · PROFILE",
        title: "Chạy baseline và profile",
        body: `
          <p>Chạy baseline 3 lần, ghi bảng TTFT/TPOT/tokens/s/VRAM. Sau đó chạy profiler và ghi 5 kernel chiếm thời gian lớn nhất.</p>
          <pre><code>python capstone/baseline.py --model Qwen/Qwen2.5-0.5B-Instruct
python capstone/profile.py --model Qwen/Qwen2.5-0.5B-Instruct</code></pre>
          <p>Điền: kernel nào thuộc prefill, kernel nào thuộc decode?</p>
        `,
        placeholder: "Baseline...\nTop kernel...\nPrefill/decode...",
        minChars: 40,
        hints: [
          "Top kernel theo CUDA time.",
          "GEMM/attention thuộc prefill?",
          "KV cache/copy/elementwise thuộc decode?"
        ],
        reveal: `
          <p>Bạn sẽ thấy các GEMM/attention lớn ở prefill và các kernel nhỏ/memory-bound ở decode. Đừng suy đoán từ tên kernel; xem timeline và thời gian. Ghi lại 3 quan sát, không chỉ bảng số.</p>
        `,
        source: "Capstone · Phase 1"
      },
      {
        id: "s4",
        type: "design",
        kicker: "PHASE 2 · TỐI ƯU",
        title: "Optimization ladder và bảng kết quả",
        body: `
          <p>Chọn tối thiểu 3 bước: precision, KV cache, batching, <code>torch.compile</code>, CUDA graphs, quantization, hoặc serving engine.</p>
          <p>Với mỗi bước, dự đoán tác động lên TTFT/TPOT/VRAM, rồi đo. Ghi một bảng trước/sau.</p>
        `,
        placeholder: "Bước 1... dự đoán... kết quả...\nBước 2...",
        minChars: 40,
        hints: [
          "Đo cùng workload sau mỗi bước.",
          "Đừng đổi nhiều thứ cùng lúc.",
          "Kiểm tra chất lượng output."
        ],
        reveal: `
          <p>Một bảng tốt có: cấu hình, TTFT, TPOT, tokens/s, VRAM, quality/notes. Kết luận phải nêu trade-off, không chỉ “nhanh hơn”. Nếu một bước không giúp, đó cũng là kết quả có giá trị.</p>
        `,
        source: "Capstone · Phase 2"
      },
      {
        id: "s5",
        type: "design",
        kicker: "PHASE 3 · SERVING",
        title: "Serve và load test",
        body: `
          <p>Chạy server một worker, streaming SSE, rồi load test với concurrency 1/4/8.</p>
          <pre><code>python capstone/serve.py --model Qwen/Qwen2.5-0.5B-Instruct
python capstone/load_test.py --concurrency 4 --requests 20</code></pre>
          <p>Ghi TTFT p50/p95, TPOT, tokens/s, error rate, VRAM. Nêu một điểm sẽ sửa trước khi tăng concurrency.</p>
        `,
        placeholder: "p50... p95... tokens/s... lỗi...\nSẽ sửa...",
        minChars: 40,
        hints: [
          "Một worker hay nhiều?",
          "Queue/backpressure?",
          "Max tokens/timeout?",
          "Nhiệt/throttle?"
        ],
        reveal: `
          <p>Một kết quả production không chỉ là tokens/s. Hãy nhìn p95, lỗi, VRAM và hành vi khi vượt ngưỡng. Nếu p95 tệ, giảm concurrency hoặc batch thông minh hơn; đừng chỉ thêm worker.</p>
        `,
        source: "Capstone · Phase 3"
      },
      {
        id: "s6",
        type: "reflect",
        kicker: "PHASE 4 · MEMO",
        title: "Viết memo production",
        body: `
          <p>Viết một memo ngắn cho team:</p>
          <ol>
            <li>3 quyết định kỹ thuật và lý do.</li>
            <li>3 rủi ro (VRAM, p95, chất lượng, chi phí...).</li>
            <li>3 việc tiếp theo, ưu tiên theo tác động.</li>
            <li>Một điều bạn vẫn chưa chắc và cách kiểm chứng.</li>
          </ol>
        `,
        placeholder: "Quyết định...\nRủi ro...\nTiếp theo...\nChưa chắc...",
        minChars: 50,
        hints: [
          "Gắn mỗi quyết định với một metric.",
          "Rủi ro phải có cách phát hiện.",
          "Đừng đề xuất GPU mới trước khi thử phần mềm."
        ],
        reveal: "",
        source: "Capstone · Phase 4"
      }
    ]
  }
];
