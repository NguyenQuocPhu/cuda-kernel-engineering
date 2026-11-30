/* lab-runner.js — soạn và chạy lab ngay trong trang bài giảng.
 *
 * Cần server cục bộ:  node tools/serve.js  rồi mở http://127.0.0.1:4173/...
 * Mỗi link tới "labs/exercises/<file>" được gắn thêm nút "▶ Làm ngay".
 * Trang /runner/ dùng cùng mã này ở chế độ toàn màn hình (chọn bài ở đầu trang).
 */
(function () {
  'use strict';

  const CM = 'https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/';
  const HDR = { 'X-Lab-Runner': '1' };
  const isHttp = /^https?:$/.test(location.protocol);

  // ------------------------------------------------------------ tiện ích
  const $ = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') el.className = v;
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids) if (kid != null) el.append(kid);
    return el;
  };
  const api = async (url, opts = {}) => {
    const r = await fetch(url, { ...opts, headers: { ...HDR, ...(opts.body ? { 'Content-Type': 'application/json' } : {}), ...(opts.headers || {}) } });
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).error || msg; } catch (e) { /* bỏ qua */ }
      throw new Error(msg);
    }
    return r;
  };
  const loadScript = (src) => new Promise((ok, fail) => {
    const s = $('script', { src });
    s.onload = ok;
    s.onerror = fail;
    document.head.append(s);
  });
  const loadCss = (href) => document.head.append($('link', { rel: 'stylesheet', href }));

  // Bài giảng hiện tại: thư mục cha của trang, vd. /2-3-simt-kernels/index.html
  function currentLecture() {
    const m = location.pathname.match(/\/(\d-\d-[a-z0-9-]+|project-[a-z0-9-]+)\//);
    return m ? m[1] : null;
  }

  // ------------------------------------------------------------ editor
  let cmReady = null;
  function ensureCodeMirror() {
    if (!cmReady) {
      cmReady = (async () => {
        loadCss(CM + 'codemirror.min.css');
        await loadScript(CM + 'codemirror.min.js');
        await Promise.all([
          loadScript(CM + 'mode/clike/clike.min.js'),
          loadScript(CM + 'mode/python/python.min.js'),
          loadScript(CM + 'mode/powershell/powershell.min.js'),
          loadScript(CM + 'addon/edit/matchbrackets.min.js')
        ]);
        return window.CodeMirror;
      })().catch(() => null);
    }
    return cmReady;
  }
  const modeFor = (f) => (/\.py$/.test(f) ? 'python' : /\.ps1$/.test(f) ? 'powershell' : 'text/x-c++src');

  // Bọc CodeMirror hoặc textarea sau cùng một giao diện nhỏ.
  async function makeEditor(host, onChange, onSave, onRun) {
    const CodeMirror = await ensureCodeMirror();
    if (CodeMirror) {
      const cm = CodeMirror(host, {
        lineNumbers: true, indentUnit: 4, tabSize: 4, indentWithTabs: false, matchBrackets: true,
        extraKeys: {
          Tab: (c) => c.replaceSelection('    '),
          'Ctrl-S': () => onSave(), 'Cmd-S': () => onSave(),
          'Ctrl-Enter': () => onRun(), 'Cmd-Enter': () => onRun()
        }
      });
      cm.on('change', onChange);
      return {
        get: () => cm.getValue(),
        set: (t, f) => { cm.setOption('mode', modeFor(f)); cm.setValue(t); cm.clearHistory(); },
        jumpTo: (re) => {
          const lines = cm.getValue().split('\n');
          const i = lines.findIndex((l) => re.test(l));
          if (i >= 0) { cm.scrollIntoView({ line: Math.max(0, i - 3), ch: 0 }, 80); cm.setCursor({ line: i, ch: lines[i].length }); }
        },
        refresh: () => cm.refresh(),
        focus: () => cm.focus()
      };
    }
    const ta = $('textarea', { class: 'lr-textarea', spellcheck: 'false' });
    ta.addEventListener('input', onChange);
    ta.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') { e.preventDefault(); document.execCommand('insertText', false, '    '); }
      if ((e.ctrlKey || e.metaKey) && e.key === 's') { e.preventDefault(); onSave(); }
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); onRun(); }
    });
    host.append(ta);
    return {
      get: () => ta.value,
      set: (t) => { ta.value = t; },
      jumpTo: (re) => {
        const i = ta.value.search(new RegExp(re.source, 'm'));
        if (i >= 0) { ta.setSelectionRange(i, i); ta.blur(); ta.focus(); }
      },
      refresh: () => {},
      focus: () => ta.focus()
    };
  }

  // ------------------------------------------------------------ panel
  class Runner {
    constructor({ standalone = false } = {}) {
      this.standalone = standalone;
      this.lecture = null;
      this.file = null;
      this.dirty = false;
      this.viewing = 'exercises';
      this.build();
    }

    build() {
      this.selLecture = $('select', { class: 'lr-select', 'aria-label': 'Bài', onchange: () => this.open(this.selLecture.value) });
      this.selFile = $('select', { class: 'lr-select', 'aria-label': 'File', onchange: () => this.pickFile(this.selFile.value) });
      this.selTarget = $('select', { class: 'lr-select', 'aria-label': 'Chạy chương trình' });
      this.inFlags = $('input', { class: 'lr-flags', placeholder: 'cờ nvcc/cl thêm (tùy chọn)', 'aria-label': 'Cờ biên dịch' });
      this.btnRun = $('button', { class: 'lr-btn lr-primary', onclick: () => this.run('exercises'), title: 'Lưu và chạy (Ctrl+Enter)' }, '▶ Chạy');
      this.btnSol = $('button', { class: 'lr-btn', onclick: () => this.run('solutions'), title: 'Chạy lời giải để so số đo' }, 'Chạy lời giải');
      this.btnStop = $('button', { class: 'lr-btn', onclick: () => this.stop(), disabled: true }, '■ Dừng');
      this.btnSave = $('button', { class: 'lr-btn', onclick: () => this.save(), title: 'Ctrl+S' }, 'Lưu');
      this.btnView = $('button', { class: 'lr-btn', onclick: () => this.toggleSolution() }, 'Xem lời giải');
      this.btnReset = $('button', { class: 'lr-btn lr-danger', onclick: () => this.reset() }, 'Khôi phục đề');
      this.status = $('span', { class: 'lr-status' }, '');
      this.editorHost = $('div', { class: 'lr-editor' });
      this.out = $('pre', { class: 'lr-out', 'aria-live': 'polite' });
      this.banner = $('div', { class: 'lr-banner', hidden: true });
      const head = $('div', { class: 'lr-head' },
        $('div', { class: 'lr-title' }, $('b', {}, 'Lab runner'), this.standalone ? this.selLecture : null, this.selFile, this.status),
        this.standalone ? null : $('button', { class: 'lr-btn lr-close', onclick: () => this.close(), 'aria-label': 'Đóng' }, '✕'));
      const bar = $('div', { class: 'lr-bar' },
        $('label', { class: 'lr-lbl' }, 'Chạy'), this.selTarget, this.inFlags, this.btnRun, this.btnStop,
        $('span', { class: 'lr-sep' }), this.btnSave, this.btnView, this.btnSol, this.btnReset);
      const split = $('div', { class: 'lr-split' }, this.editorHost,
        $('div', { class: 'lr-outwrap' }, $('div', { class: 'lr-outhead' }, 'Kết quả',
          $('button', { class: 'lr-link', onclick: () => { this.out.textContent = ''; } }, 'xóa')), this.out));
      this.resizer = $('div', { class: 'lr-resize', title: 'Kéo để đổi độ rộng', 'aria-hidden': 'true' });
      this.root = $('section', { class: 'lr' + (this.standalone ? ' lr-standalone' : ''), role: 'dialog', 'aria-label': 'Lab runner', hidden: !this.standalone },
        this.resizer, head, this.banner, bar, split);
      (this.standalone ? document.querySelector('#lr-mount') || document.body : document.body).append(this.root);

      this.editorReady = makeEditor(this.editorHost, () => this.markDirty(true), () => this.save(), () => this.run('exercises'));
      // Esc chỉ đóng khi đang phủ toàn màn hình (màn hình hẹp); khi gắn cạnh thì dùng nút ✕.
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !this.standalone && !this.root.hidden && !this.root.classList.contains('lr-dock')) this.close();
      });
      this.width = (() => { try { return Number(localStorage.getItem('lr-width')) || 0; } catch (e) { return 0; } })();
      window.addEventListener('resize', () => this.layout());
      this.initResize();
      window.addEventListener('beforeunload', (e) => { if (this.dirty) { e.preventDefault(); e.returnValue = ''; } });
    }

    // ---- bố cục: gắn cạnh phải (màn hình rộng) hoặc phủ toàn màn hình (màn hình hẹp)
    clampWidth(w) {
      const min = 380, max = Math.max(min, innerWidth - 420);
      return Math.round(Math.min(max, Math.max(min, w || innerWidth * 0.46)));
    }

    // Phần tử đang ở gần đầu màn hình đọc: dùng để giữ chỗ khi bài giảng đổi độ rộng.
    // Dò nhiều điểm từ đầu vùng đọc xuống, lấy phần tử "nhỏ" đầu tiên (đoạn văn, dòng
    // danh sách, khối code...) — bỏ qua các khối bao lớn như <article>.
    readingAnchor() {
      const topbar = document.querySelector('.topbar');
      const top = (topbar ? topbar.getBoundingClientRect().bottom : 0) + 16;
      const right = !this.root.hidden && this.root.classList.contains('lr-dock') ? this.root.getBoundingClientRect().left : innerWidth;
      for (let y = top; y < Math.min(innerHeight, top + 400); y += 24) {
        for (const fx of [0.45, 0.3, 0.6]) {
          const el = document.elementFromPoint(Math.max(20, right * fx), y);
          if (!el || this.root.contains(el) || el === document.body || el === document.documentElement) continue;
          const r = el.getBoundingClientRect();
          if (r.height > 0 && r.height < innerHeight * 0.6) return el;
        }
      }
      return null;
    }

    // Tắt scroll anchoring của trình duyệt trong lúc đổi bố cục (mình tự cuộn bù).
    holdAnchoring() {
      const html = document.documentElement;
      html.classList.add('lr-noanchor');
      clearTimeout(this.anchorTimer);
      this.anchorTimer = setTimeout(() => html.classList.remove('lr-noanchor'), 300);
    }

    layout(anchor) {
      if (this.standalone) return;
      const html = document.documentElement;
      this.holdAnchoring();
      const open = !this.root.hidden;
      const dock = open && innerWidth >= 900;
      anchor = anchor || this.readingAnchor();
      const before = anchor ? anchor.getBoundingClientRect().top : 0;
      this.root.classList.toggle('lr-dock', dock);
      html.classList.toggle('lr-docked', dock);
      html.classList.toggle('lr-lock', open && !dock);
      if (dock) {
        const w = this.clampWidth(this.width);
        html.style.setProperty('--lr-w', w + 'px');
        html.classList.toggle('lr-narrow', innerWidth - w < 1100);   // bài giảng hẹp: ẩn mục lục
      } else {
        html.classList.remove('lr-narrow');
      }
      // Chữ dàn lại theo độ rộng mới -> cuộn bù để chỗ đang đọc đứng yên.
      if (anchor && anchor.isConnected) {
        const delta = anchor.getBoundingClientRect().top - before;
        if (Math.abs(delta) > 1) window.scrollBy({ top: delta, behavior: 'instant' });
      }
      this.editorReady.then((ed) => ed.refresh());
    }

    initResize() {
      const html = document.documentElement;
      this.resizer.addEventListener('pointerdown', (e) => {
        if (!this.root.classList.contains('lr-dock')) return;
        e.preventDefault();
        this.resizer.setPointerCapture(e.pointerId);
        html.classList.add('lr-resizing');
        const move = (ev) => {
          this.holdAnchoring();
          this.width = this.clampWidth(innerWidth - ev.clientX);
          html.style.setProperty('--lr-w', this.width + 'px');
          html.classList.toggle('lr-narrow', innerWidth - this.width < 1100);
          if (anchor) window.scrollBy({ top: anchor.getBoundingClientRect().top - before, behavior: 'instant' });
        };
        this.holdAnchoring();
        const anchor = this.readingAnchor();
        const before = anchor ? anchor.getBoundingClientRect().top : 0;
        const up = () => {
          html.classList.remove('lr-resizing');
          this.holdAnchoring();
          if (anchor) window.scrollBy({ top: anchor.getBoundingClientRect().top - before, behavior: 'instant' });
          this.resizer.removeEventListener('pointermove', move);
          this.resizer.removeEventListener('pointerup', up);
          try { localStorage.setItem('lr-width', String(this.width)); } catch (err) { /* bỏ qua */ }
          this.layout(anchor);
        };
        this.resizer.addEventListener('pointermove', move);
        this.resizer.addEventListener('pointerup', up);
      });
      // Nhấp đúp tay nắm: về độ rộng mặc định
      this.resizer.addEventListener('dblclick', () => {
        this.width = 0;
        try { localStorage.removeItem('lr-width'); } catch (err) { /* bỏ qua */ }
        this.layout();
      });
    }

    // Nạp nội dung bằng chương trình: không tính là người học sửa.
    async setContent(text, file) {
      const ed = await this.editorReady;
      this.loading = true;
      try { ed.set(text, file); } finally { this.loading = false; }
    }

    markDirty(d) {
      if (this.loading || this.viewing !== 'exercises') return;
      this.dirty = d;
      this.status.textContent = d ? '● chưa lưu' : '';
    }

    async open(lecture, file, anchor) {
      if (this.dirty && !confirm('Bạn có thay đổi chưa lưu. Bỏ qua?')) return;
      const wasHidden = this.root.hidden;
      this.root.hidden = false;
      if (wasHidden) this.layout(anchor);
      const ed = await this.editorReady;
      try {
        const info = await (await api(`/api/labs?lecture=${encodeURIComponent(lecture)}`)).json();
        this.lecture = lecture;
        this.selFile.replaceChildren(...info.files.map((f) => $('option', { value: f }, f)));
        this.selTarget.replaceChildren(...info.targets.map((t) => $('option', { value: t.id }, t.label)));
        if (this.standalone) this.selLecture.value = lecture;
        await this.pickFile(file && info.files.includes(file) ? file : info.files[0], true);
      } catch (e) {
        this.say(`Không mở được lab: ${e.message}`);
      }
      ed.refresh();
    }

    async pickFile(f, skipConfirm) {
      if (!skipConfirm && this.dirty && !confirm('Bạn có thay đổi chưa lưu. Bỏ qua?')) { this.selFile.value = this.file; return; }
      const ed = await this.editorReady;
      this.file = f;
      this.selFile.value = f;
      this.viewing = 'exercises';
      this.btnView.textContent = 'Xem lời giải';
      this.btnRun.textContent = '▶ Chạy';
      this.banner.hidden = true;
      const { content } = await (await api(`/api/file?lecture=${this.lecture}&src=exercises&path=${encodeURIComponent(f)}`)).json();
      await this.setContent(content, f);
      this.markDirty(false);
      ed.jumpTo(/TODO: viết code ở đây|TODO\(/);
      // Chọn mục chạy tương ứng file
      const base = f.replace(/\.(cu|cpp|py|h|cuh|ps1)$/, '');
      const opts = [...this.selTarget.options].map((o) => o.value);
      const dir = f.includes('/') ? f.split('/')[0] : null;
      const match = opts.find((o) => o.replace(/\.(cu|cpp|py)$/, '') === base) || (dir && opts.find((o) => o.startsWith(dir + '/')));
      if (match) this.selTarget.value = match;
    }

    async save() {
      if (this.viewing !== 'exercises' || !this.file) return true;
      const ed = await this.editorReady;
      try {
        await api('/api/file', { method: 'PUT', body: JSON.stringify({ lecture: this.lecture, path: this.file, content: ed.get() }) });
        this.markDirty(false);
        this.status.textContent = '✓ đã lưu';
        setTimeout(() => { if (!this.dirty) this.status.textContent = ''; }, 1500);
        return true;
      } catch (e) {
        this.say(`Không lưu được: ${e.message}`);
        return false;
      }
    }

    async toggleSolution() {
      const ed = await this.editorReady;
      if (this.viewing === 'exercises') {
        if (this.dirty) await this.save();
        if (!confirm('Mở lời giải? Hãy thử tự làm trước — xem lời giải sớm sẽ mất phần học.')) return;
        const r = await api(`/api/file?lecture=${this.lecture}&src=solutions&path=${encodeURIComponent(this.file)}`).catch(() => null);
        if (!r) return this.say('File này không có lời giải riêng.');
        const text = (await r.json()).content;
        this.dirty = false;
        this.status.textContent = '';
        this.viewing = 'solutions';
        await this.setContent(text, this.file);
        this.btnView.textContent = 'Quay lại bài làm';
        this.btnRun.textContent = '▶ Chạy lời giải';
        this.banner.textContent = 'Đang xem LỜI GIẢI (chỉ đọc, sửa ở đây sẽ không được lưu). Nút Chạy lúc này chạy lời giải.';
        this.banner.hidden = false;
      } else {
        await this.pickFile(this.file, true);
      }
    }

    async reset() {
      if (!confirm(`Khôi phục "${this.file}" về đề gốc? Toàn bộ code bạn viết trong file này sẽ mất.`)) return;
      try {
        const r = await (await api('/api/reset', { method: 'POST', body: JSON.stringify({ lecture: this.lecture, path: this.file }) })).json();
        await this.pickFile(this.file, true);
        this.say(r.log || 'Đã khôi phục.');
      } catch (e) {
        this.say(`Không khôi phục được: ${e.message}`);
      }
    }

    say(text) {
      this.out.append($('span', { class: 'lr-note' }, text + '\n'));
      this.out.scrollTop = this.out.scrollHeight;
    }

    static classify(line) {
      if (/^\[xong/.test(line)) return /exit 0 ·/.test(line) ? 'lr-cmd' : 'lr-bad';
      if (/deu dung|\(0 FAIL\)/.test(line)) return 'lr-good';
      if (/\bFAIL\b|\berror\b|\bError\b|fatal|lỗi|Traceback/.test(line)) return 'lr-bad';
      if (/\bOK\b/.test(line)) return 'lr-good';
      if (/^\$ /.test(line)) return 'lr-cmd';
      return '';
    }

    // Stream có thể cắt ngang một dòng: gom tới khi đủ dòng rồi mới tô màu.
    appendOutput(text, flush = false) {
      const atBottom = this.out.scrollHeight - this.out.scrollTop - this.out.clientHeight < 40;
      this.pending = (this.pending || '') + text;
      const parts = this.pending.split(/(?<=\n)/);
      this.pending = flush || parts[parts.length - 1].endsWith('\n') ? '' : parts.pop();
      for (const line of parts) {
        const cls = Runner.classify(line);
        if (cls === 'lr-good') this.tally.ok++;
        if (cls === 'lr-bad' && !/^\[xong/.test(line)) this.tally.fail++;
        this.out.append(cls ? $('span', { class: cls }, line) : document.createTextNode(line));
      }
      if (atBottom) this.out.scrollTop = this.out.scrollHeight;
    }

    summarize() {
      const { ok, fail } = this.tally;
      if (fail) this.out.append($('span', { class: 'lr-sum lr-sum-bad' }, `✗ còn ${fail} dòng FAIL/lỗi — xem các dòng đỏ ở trên.\n`));
      else if (ok) this.out.append($('span', { class: 'lr-sum lr-sum-good' }, `✓ ${ok} dòng OK, không có FAIL.\n`));
      else this.out.append($('span', { class: 'lr-sum' }, 'Lab này không tự chấm OK/FAIL — đọc số đo và trả lời câu hỏi trong đề.\n'));
      this.out.scrollTop = this.out.scrollHeight;
    }

    async run(src) {
      if (this.running) return;
      if (this.viewing === 'solutions') src = 'solutions';   // đang xem lời giải thì chạy đúng thứ đang xem
      if (src === 'exercises' && this.viewing === 'exercises' && !(await this.save())) return;
      this.running = true;
      this.btnRun.disabled = this.btnSol.disabled = true;
      this.btnStop.disabled = false;
      this.out.textContent = '';
      this.pending = '';
      this.tally = { ok: 0, fail: 0 };
      this.say(src === 'solutions' ? '— chạy LỜI GIẢI —' : '— chạy bài làm của bạn —');
      try {
        const r = await api('/api/run', {
          method: 'POST',
          body: JSON.stringify({ lecture: this.lecture, target: this.selTarget.value, src, flags: this.inFlags.value })
        });
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          this.appendOutput(dec.decode(value, { stream: true }));
        }
        this.appendOutput(dec.decode(), true);
        this.summarize();
      } catch (e) {
        this.say(`Không chạy được: ${e.message}`);
      } finally {
        this.running = false;
        this.btnRun.disabled = this.btnSol.disabled = false;
        this.btnStop.disabled = true;
      }
    }

    async stop() { await api('/api/stop', { method: 'POST', body: '{}' }).catch(() => {}); }

    close() {
      if (this.dirty && !confirm('Bạn có thay đổi chưa lưu. Đóng luôn?')) return;
      const anchor = this.readingAnchor();   // lấy trước khi ẩn bảng
      this.root.hidden = true;
      this.layout(anchor);
    }
  }

  // ------------------------------------------------------------ gắn vào trang
  async function serverUp() {
    if (!isHttp) return false;
    try { await api('/api/ping'); return true; } catch (e) { return false; }
  }

  async function initLecturePage(upPromise) {
    const lecture = currentLecture();
    const links = [...document.querySelectorAll('a[href*="labs/exercises/"], a[href^="exercises/"]')];
    if (!lecture || !links.length) return;
    const up = await upPromise;
    let runner = null;
    let hinted = false;
    for (const a of links) {
      const m = a.getAttribute('href').match(/exercises\/(.+)$/);
      if (!m) continue;
      const file = decodeURIComponent(m[1]).replace(/\/$/, '');
      if (up) {
        const btn = $('button', { class: 'lr-launch', type: 'button', title: 'Mở trình soạn và chạy ngay trong trang' }, '▶ Làm ngay');
        btn.addEventListener('click', async (e) => {
          e.preventDefault();
          runner = runner || new Runner();
          // file là thư mục (vd. lab2_sepcomp/build.ps1 hoặc lab2_own_kernel/run.py) vẫn mở đúng
          runner.open(lecture, file, btn);   // giữ đoạn đề bài vừa bấm ở nguyên chỗ trên màn hình
        });
        a.after(' ', btn);
      } else if (!hinted) {
        hinted = true;
        a.closest('p, li, td')?.append($('span', { class: 'lr-hint' },
          ' · Muốn gõ code và chạy ngay trong trang: chạy ', $('code', {}, 'node tools/serve.js'),
          ' rồi mở bài này qua ', $('code', {}, 'http://127.0.0.1:4173/'), '.'));
      }
    }
  }

  async function initStandalone(mount) {
    if (!(await serverUp())) {
      mount.append($('p', { class: 'lr-hint' }, 'Không kết nối được server. Chạy ', $('code', {}, 'node tools/serve.js'),
        ' trong thư mục bai-giang-cuda-chuong-2 rồi mở ', $('code', {}, 'http://127.0.0.1:4173/runner/'), '.'));
      return;
    }
    const lectures = JSON.parse(mount.dataset.lectures || '[]');
    const runner = new Runner({ standalone: true });
    runner.selLecture.replaceChildren(...lectures.map(([id, label]) => $('option', { value: id }, label)));
    const want = new URLSearchParams(location.search);
    runner.open(want.get('lecture') || lectures[0][0], want.get('file') || undefined);
  }

  // ------------------------------------------------------------ bảng ghi số đo
  // Ô trống trong các bảng "Dự đoán / Đo được / Máy bạn" thành ô nhập được.
  // Lưu ngay vào localStorage; nếu server chạy, lưu thêm vào <bài>/labs/my-notes.json.
  // Khóa mỗi ô = mục chứa bảng + nhãn hàng + tên cột (không phụ thuộc thứ tự bảng).
  async function initNotes(lecture, upPromise) {
    const tables = [...document.querySelectorAll('table')].filter(
      (t) => !t.closest('.lr') && [...t.querySelectorAll('tbody td')].some((td) => !td.textContent.trim())
    );
    if (!lecture || !tables.length) return;

    const LS = `lr-notes:${lecture}`;
    let notes = {};
    try { notes = JSON.parse(localStorage.getItem(LS) || '{}'); } catch (e) { notes = {}; }
    const headings = [...document.querySelectorAll('h2[id], h3[id], h4[id]')];
    const sectionOf = (el) => {
      let id = 'top';
      for (const h of headings) if (h.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) id = h.id;
      return id;
    };

    const cells = [];
    const hints = [];
    for (const t of tables) {
      const sec = sectionOf(t);
      const heads = [...t.querySelectorAll('thead th')].map((th) => th.textContent.trim());
      [...t.querySelectorAll('tbody tr')].forEach((tr, ri) => {
        const tds = [...tr.children];
        const row = (tds[0] && tds[0].textContent.trim()) || `hàng ${ri + 1}`;
        tds.forEach((td, ci) => {
          if (td.textContent.trim()) return;
          const key = `${sec}|${row}|${heads[ci] || 'cột ' + (ci + 1)}`;
          td.contentEditable = 'true';
          td.spellcheck = false;
          td.classList.add('lr-cell');
          td.dataset.key = key;
          td.setAttribute('role', 'textbox');
          td.setAttribute('aria-label', `${row} — ${heads[ci] || ''}`);
          if (notes[key]) td.textContent = notes[key].v;
          cells.push(td);
        });
      });
      const hint = $('div', { class: 'lr-cellhint' }, '✎ Bấm vào ô trống để ghi số · tự lưu');
      (t.closest('.table-wrap') || t).after(hint);
      hints.push(hint);
    }

    const setHint = (text) => hints.forEach((h) => { h.textContent = text; });
    let up = false;
    let timer = null;
    const pushServer = () => {
      clearTimeout(timer);
      timer = setTimeout(async () => {
        if (!up) return;
        try {
          await api('/api/notes', { method: 'PUT', body: JSON.stringify({ lecture, notes }) });
          setHint(`✎ Bấm vào ô trống để ghi số · ✓ đã lưu ${new Date().toLocaleTimeString()} (trình duyệt + labs/my-notes.json)`);
        } catch (e) {
          setHint(`✎ Đã lưu trong trình duyệt · ⚠ chưa lưu được vào file: ${e.message}`);
        }
      }, 500);
    };
    const save = (td) => {
      notes[td.dataset.key] = { v: td.textContent.trim().slice(0, 400), t: Date.now() };
      try { localStorage.setItem(LS, JSON.stringify(notes)); } catch (e) { /* chế độ riêng tư: chỉ còn file */ }
      if (up) pushServer();
      else setHint(`✎ Bấm vào ô trống để ghi số · ✓ đã lưu trong trình duyệt ${new Date().toLocaleTimeString()}`);
    };

    for (const td of cells) {
      td.addEventListener('input', () => save(td));
      td.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {          // Enter: sang ô kế tiếp như bảng tính
          e.preventDefault();
          const next = cells[cells.indexOf(td) + (e.shiftKey ? -1 : 1)];
          if (next) next.focus(); else td.blur();
        }
      });
      td.addEventListener('paste', (e) => {   // chỉ dán chữ thuần
        e.preventDefault();
        document.execCommand('insertText', false, (e.clipboardData.getData('text/plain') || '').replace(/\s+/g, ' '));
      });
      td.addEventListener('blur', () => { if (!td.textContent.trim()) td.textContent = ''; });
    }

    // Gộp với bản trên server (lấy giá trị mới hơn theo từng ô)
    up = await upPromise;
    if (!up) return;
    try {
      const server = (await (await api(`/api/notes?lecture=${encodeURIComponent(lecture)}`)).json()).notes || {};
      let changed = false;
      for (const [k, v] of Object.entries(server)) {
        if (!notes[k] || notes[k].t < v.t) { notes[k] = v; changed = true; }
      }
      const serverBehind = Object.entries(notes).some(([k, v]) => !server[k] || server[k].t < v.t);
      if (changed) {
        try { localStorage.setItem(LS, JSON.stringify(notes)); } catch (e) { /* bỏ qua */ }
        for (const td of cells) if (document.activeElement !== td && notes[td.dataset.key]) td.textContent = notes[td.dataset.key].v;
      }
      if (serverBehind) pushServer();
      setHint('✎ Bấm vào ô trống để ghi số · tự lưu (trình duyệt + labs/my-notes.json)');
    } catch (e) { /* server cũ không có /api/notes: chỉ lưu trình duyệt */ }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const mount = document.querySelector('#lr-mount');
    if (mount) { initStandalone(mount); return; }
    const up = serverUp();
    initLecturePage(up);
    initNotes(currentLecture(), up);
  });
})();
