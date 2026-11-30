#!/usr/bin/env node
/**
 * build.js — dựng bài giảng HTML từ bai-giang-cuda-platform.md
 *
 *   node build.js
 *
 * Không dùng thư viện ngoài. Đầu ra: index.html (CSS/JS nhúng sẵn).
 */

'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = __dirname;
const MD_FILE = path.join(ROOT, 'bai-giang-cuda-platform.md');
const OUT_FILE = path.join(ROOT, 'index.html');

let md = fs
  .readFileSync(MD_FILE, 'utf8')
  .replace(/^\uFEFF/, '')
  .replace(/\r\n/g, '\n');

/* ------------------------------------------------------------- metadata */

const meta = {};
const lines = md.split('\n');
const metaStart = lines.findIndex((line) => /^\|\s*\|\s*\|\s*$/.test(line));

if (metaStart !== -1) {
  let metaEnd = metaStart + 2;
  while (metaEnd < lines.length && lines[metaEnd].trim().startsWith('|')) metaEnd += 1;
  for (let i = metaStart + 2; i < metaEnd; i += 1) {
    const cells = lines[i]
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((cell) => cell.trim());
    if (cells.length >= 2) {
      const key = cells[0].replace(/\*\*/g, '').trim();
      meta[key] = cells[1];
    }
  }
  lines.splice(metaStart, metaEnd - metaStart);
  md = lines.join('\n');
}

const titleMatch = md.match(/^#\s+(.+)$/m);
let docTitle = 'Bài giảng 1.3 — Nền tảng CUDA';
if (titleMatch) {
  docTitle = titleMatch[1].trim();
  md = md.replace(titleMatch[0], '');
}

// Bản HTML có mục lục tự sinh: bỏ mục lục thủ công trong Markdown.
const manualTocStart = md.indexOf('## Mục lục');
const firstSection = md.indexOf('## 1. Mục tiêu học tập');
if (manualTocStart !== -1 && firstSection > manualTocStart) {
  md = md.slice(0, manualTocStart) + md.slice(firstSection);
}

const sourceUrl =
  (meta['URL gốc'] || '').trim() ||
  'https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html';
const updated = (meta['Biên soạn'] || '22/11/2026').trim();
const durationMatch = (meta['Thời lượng gợi ý'] || '90 phút').match(/\d+/);
const duration = durationMatch ? durationMatch[0] : '90';

/* --------------------------------------------------------------- helpers */

const escapeHtml = (value) =>
  String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

function slugify(value) {
  return value
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

function inline(raw) {
  const stash = [];
  let text = String(raw);

  // Bảo vệ inline code trước khi xử lý markdown.
  text = text.replace(/`([^`]+)`/g, (match, code) => {
    stash.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0001${stash.length - 1}\u0002`;
  });

  text = escapeHtml(text);

  // Liên kết markdown.
  text = text.replace(
    /\[([^\]]+)\]\(([^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );

  // URL trần.
  text = text.replace(/(^|[\s(])(https?:\/\/[^\s<]+)/g, (match, prefix, url) => {
    let tail = '';
    while (/[.,;:]$/.test(url)) {
      tail = url.slice(-1) + tail;
      url = url.slice(0, -1);
    }
    return `${prefix}<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>${tail}`;
  });

  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(
    /(^|[\s(])\*([^*\n]+)\*(?=$|[\s.,;:!?)]|<)/g,
    '$1<em>$2</em>'
  );

  text = text.replace(/\u0001(\d+)\u0002/g, (match, index) => stash[Number(index)]);
  return text;
}

const CHAPTERS = [
  { from: 1, to: 3, label: 'Nhập môn' },
  { from: 4, to: 6, label: 'Phần cứng & phần mềm' },
  { from: 7, to: 11, label: 'Mã máy & tương thích' },
  { from: 12, to: 15, label: 'Vận hành & thực hành' },
  { from: 16, to: 19, label: 'Ôn tập & tra cứu' },
];

const toc = [];
let sections = 0;

function renderHeading(level, rawText) {
  const text = rawText.trim();
  let number = '';
  let headingText = text;
  let id = slugify(text);
  let match;

  if (level === 2 && (match = text.match(/^(\d+)\.\s+(.+)$/))) {
    number = match[1];
    headingText = match[2];
    id = `sec-${number}`;
    sections += 1;
    toc.push({ id, number, title: headingText, section: Number(number) });
  } else if (level === 3 && (match = text.match(/^(\d+\.\d+)\.\s+(.+)$/))) {
    number = match[1];
    headingText = match[2];
    id = `sec-${number.replace(/\./g, '-')}`;
  } else if (level === 4 && (match = text.match(/^(\d+\.\d+\.\d+)\.\s+(.+)$/))) {
    number = match[1];
    headingText = match[2];
    id = `sec-${number.replace(/\./g, '-')}`;
  }

  const anchor = `<a class="heading-anchor" href="#${id}" aria-label="Liên kết tới mục này">#</a>`;

  if (level === 2) {
    const displayNumber = String(number || sections).padStart(2, '0');
    return `<h2 id="${id}"><span class="sec-num">${displayNumber}</span><span class="sec-title">${inline(
      headingText
    )}</span>${anchor}</h2>`;
  }
  if (level === 3) {
    return `<h3 id="${id}"><span class="h3-num">${number}</span>${inline(headingText)}${anchor}</h3>`;
  }
  if (level === 4) {
    return `<h4 id="${id}">${inline(headingText)}${anchor}</h4>`;
  }
  return `<h${level} id="${id}">${inline(headingText)}${anchor}</h${level}>`;
}

/* ------------------------------------------------------------- pipeline */

function renderPipeline() {
  return `
<div class="pipeline" role="img" aria-label="Sơ đồ đường đi của kernel: mã CUDA C++ qua nvcc thành PTX, qua ptxas thành cubin, đóng gói vào fatbin; khi chạy có ba nhánh: chạy trực tiếp, JIT từ PTX, hoặc off-target finalization.">
  <p class="pipe-title">Đường đi của một kernel</p>
  <div class="pipe-row">
    <div class="pipe-node">
      <span class="pipe-step">01 · SOURCE</span>
      <strong>Mã CUDA C++</strong>
      <code>app.cu</code>
    </div>
    <div class="pipe-link"><span>nvcc</span></div>
    <div class="pipe-node">
      <span class="pipe-step">02 · VIRTUAL ISA</span>
      <strong>PTX</strong>
      <code>compute_XX</code>
    </div>
    <div class="pipe-link"><span>ptxas</span></div>
    <div class="pipe-node">
      <span class="pipe-step">03 · GPU BINARY</span>
      <strong>Cubin</strong>
      <code>sm_XX</code>
    </div>
    <div class="pipe-link"><span>đóng gói</span></div>
    <div class="pipe-node pipe-node--accent">
      <span class="pipe-step">04 · CONTAINER</span>
      <strong>Fatbin</strong>
      <code>cubin + PTX</code>
    </div>
  </div>
  <div class="pipe-down">Executable / Library &nbsp;=&nbsp; CPU code &nbsp;+&nbsp; fatbin</div>
  <div class="pipe-row pipe-row--choices">
    <div class="pipe-choice">
      <span class="tag tag-green">CUBIN PHÙ HỢP</span>
      <strong>Chạy trực tiếp</strong>
      <small>on-target · nạp nhanh nhất</small>
    </div>
    <div class="pipe-choice">
      <span class="tag tag-blue">CHỈ CÓ PTX</span>
      <strong>JIT compile</strong>
      <small>tương thích tiến · chậm hơn</small>
    </div>
    <div class="pipe-choice">
      <span class="tag tag-amber">CC 10.0+ · CÙNG FAMILY</span>
      <strong>Off-target finalization</strong>
      <small>re-finalize cubin · rẻ hơn JIT</small>
    </div>
  </div>
  <div class="pipe-cache">Kết quả JIT / finalization → <strong>compute cache</strong> · tự vô hiệu khi nâng cấp driver</div>
</div>`;
}

/* ------------------------------------------------------------ md parser */

function splitRow(row) {
  return row
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

function parseBlocks(sourceLines) {
  const output = [];
  let i = 0;

  while (i < sourceLines.length) {
    const line = sourceLines[i];

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Đường kẻ ngang: bỏ qua (tiêu đề mục đã có đường kẻ riêng).
    if (/^\s*-{3,}\s*$/.test(line)) {
      i += 1;
      continue;
    }

    // Fenced code
    if (/^```/.test(line)) {
      const lang = line.replace(/^```/, '').trim() || 'text';
      const codeLines = [];
      i += 1;
      while (i < sourceLines.length && !/^```/.test(sourceLines[i])) {
        codeLines.push(sourceLines[i]);
        i += 1;
      }
      i += 1;

      if (lang === 'mermaid') {
        output.push(renderPipeline());
        continue;
      }

      const code = codeLines.join('\n');
      const label =
        { bash: 'Bash', sh: 'Shell', cpp: 'C++', c: 'C', text: 'Sơ đồ', json: 'JSON' }[lang] ||
        lang.toUpperCase();
      output.push(`<div class="code-block${lang === 'text' ? ' code-block--text' : ''}">
  <div class="code-head">
    <span class="code-dots" aria-hidden="true"><i></i><i></i><i></i></span>
    <span class="code-lang">${escapeHtml(label)}</span>
    <button class="copy-btn" type="button">Sao chép</button>
  </div>
  <pre><code class="language-${escapeHtml(lang)}">${escapeHtml(code)}</code></pre>
</div>`);
      continue;
    }

    // Headings
    const heading = line.match(/^(#{2,4})\s+(.+)$/);
    if (heading) {
      output.push(renderHeading(heading[1].length, heading[2]));
      i += 1;
      continue;
    }

    // Details block
    if (line.trim() === '<details>') {
      const inner = [];
      i += 1;
      while (i < sourceLines.length && sourceLines[i].trim() !== '</details>') {
        inner.push(sourceLines[i]);
        i += 1;
      }
      i += 1;
      let summary = '<summary>Đáp án gợi ý</summary>';
      let body = inner;
      if (inner.length && inner[0].trim().startsWith('<summary>')) {
        summary = inner[0].trim();
        body = inner.slice(1);
      }
      output.push(`<details class="answers">${summary}<div class="answers-body">
${parseBlocks(body).join('\n')}
</div></details>`);
      continue;
    }

    // Tables
    if (
      line.trim().startsWith('|') &&
      i + 1 < sourceLines.length &&
      /^\|?[\s:|-]+\|?$/.test(sourceLines[i + 1].trim())
    ) {
      const header = splitRow(line);
      i += 2;
      const rows = [];
      while (i < sourceLines.length && sourceLines[i].trim().startsWith('|')) {
        rows.push(splitRow(sourceLines[i]));
        i += 1;
      }
      const thead = header.map((cell) => `<th>${inline(cell)}</th>`).join('');
      const tbody = rows
        .map((row) => `<tr>${row.map((cell) => `<td>${inline(cell)}</td>`).join('')}</tr>`)
        .join('\n');
      output.push(`<div class="table-wrap"><table>
<thead><tr>${thead}</tr></thead>
<tbody>
${tbody}
</tbody>
</table></div>`);
      continue;
    }

    // Blockquotes
    if (/^>\s?/.test(line)) {
      const quoteLines = [];
      while (i < sourceLines.length && /^>\s?/.test(sourceLines[i])) {
        quoteLines.push(sourceLines[i].replace(/^>\s?/, ''));
        i += 1;
      }
      const rawQuote = quoteLines.join(' ');
      let kind = '';
      if (/Cảnh báo/.test(rawQuote)) kind = ' warn';
      else if (/Mẹo/.test(rawQuote)) kind = ' tip';
      else if (/Quy tắc nhớ/.test(rawQuote)) kind = ' rule';
      output.push(
        `<blockquote class="callout${kind}">${parseBlocks(quoteLines).join('\n')}</blockquote>`
      );
      continue;
    }

    // Lists
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const result = parseList(sourceLines, i, (line.match(/^(\s*)/) || ['', ''])[1].length);
      output.push(result.html);
      i = result.next;
      continue;
    }

    // Images (possibly with a caption on the next line)
    const imageMatch = line.trim().match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imageMatch) {
      const alt = imageMatch[1];
      let src = imageMatch[2];
      if (src.startsWith('images/gpu-') || src.startsWith('images/grid-')) {
        src = src.replace('images/', 'images/web/');
      }
      const isDark = /gpu-cpu|grid-of-thread/.test(src);
      const isPortrait = /fatbin/.test(src);
      i += 1;

      let caption = '';
      if (i < sourceLines.length) {
        const next = sourceLines[i].trim();
        if (/^\*[^*].*\*$/.test(next)) {
          caption = next.replace(/^\*/, '').replace(/\*$/, '');
          i += 1;
        }
      }

      const klass = ['figure'];
      if (isDark) klass.push('figure--dark');
      if (isPortrait) klass.push('figure--portrait');

      output.push(`<figure class="${klass.join(' ')}">
  <div class="figure-media">
    <a href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer">
      <img src="${escapeHtml(src)}" alt="${escapeHtml(alt)}" loading="lazy" decoding="async">
    </a>
  </div>
  ${caption ? `<figcaption>${inline(caption)}</figcaption>` : ''}
</figure>`);
      continue;
    }

    // Paragraph
    const paragraph = [];
    while (i < sourceLines.length) {
      const current = sourceLines[i];
      if (!current.trim()) break;
      if (/^(#{2,4})\s+/.test(current)) break;
      if (/^```/.test(current)) break;
      if (/^>\s?/.test(current)) break;
      if (/^\s*([-*]|\d+\.)\s+/.test(current)) break;
      if (current.trim() === '<details>') break;
      if (
        current.trim().startsWith('|') &&
        i + 1 < sourceLines.length &&
        /^\|?[\s:|-]+\|?$/.test(sourceLines[i + 1].trim())
      ) {
        break;
      }
      paragraph.push(current.trim());
      i += 1;
    }
    if (paragraph.length) {
      output.push(`<p>${inline(paragraph.join(' '))}</p>`);
    }
  }

  return output;
}

function parseList(sourceLines, start, indent) {
  const firstMatch = sourceLines[start].match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
  const ordered = /^\d+\.$/.test(firstMatch[2]);
  let html = ordered ? '<ol>' : '<ul>';
  let i = start;

  while (i < sourceLines.length) {
    const match = sourceLines[i].match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
    if (!match) break;
    const currentIndent = match[1].length;
    const currentOrdered = /^\d+\.$/.test(match[2]);

    if (currentIndent < indent) break;

    if (currentIndent > indent) {
      const nested = parseList(sourceLines, i, currentIndent);
      html = html.replace(/<\/li>\s*$/, nested.html + '</li>');
      i = nested.next;
      continue;
    }

    if (currentOrdered !== ordered) break;

    html += `<li>${inline(match[3].trim())}</li>`;
    i += 1;
  }

  html += ordered ? '</ol>' : '</ul>';
  return { html, next: i };
}

/* ------------------------------------------------------------ build html */

const bodyHtml = parseBlocks(md.split('\n')).join('\n');

if (sections === 0) {
  // fallback: cho tài liệu không đánh số
  toc.push({ id: 'noi-dung', number: '00', title: 'Nội dung', section: 1 });
}

const plain = md
  .replace(/```[\s\S]*?```/g, ' ')
  .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
  .replace(/\[[^\]]*\]\([^)]*\)/g, ' ')
  .replace(/[#>*_`|~-]/g, ' ')
  .replace(/https?:\/\/\S+/g, ' ');
const wordCount = plain.split(/\s+/).filter(Boolean).length;
const readingMinutes = Math.max(1, Math.round(wordCount / 220));
const figureCount = (md.match(/^!\[/gm) || []).length;
const codeCount = (md.match(/^```(?!mermaid)/gm) || []).length;

let tocHtml = '';
if (sections > 0) {
  CHAPTERS.forEach((chapter, index) => {
    const items = toc.filter((item) => item.section >= chapter.from && item.section <= chapter.to);
    if (!items.length) return;
    tocHtml += `<div class="toc-group">
  <div class="toc-group-label">${String(index + 1).padStart(2, '0')} · ${chapter.label}</div>
${items
  .map(
    (item) =>
      `  <a href="#${item.id}"><span class="n">${String(item.number).padStart(2, '0')}</span><span>${inline(
        item.title
      )}</span></a>`
  )
  .join('\n')}
</div>`;
  });
} else {
  tocHtml = `<div class="toc-group"><a href="#noi-dung"><span class="n">00</span><span>Nội dung</span></a></div>`;
}

const css = fs.readFileSync(path.join(ROOT, 'assets', 'lecture.css'), 'utf8');

const plateOn = new Set([9, 10, 21, 22]);
let plateCells = '';
for (let cell = 0; cell < 96; cell += 1) {
  plateCells += `<span class="plate-cell${plateOn.has(cell) ? ' on' : ''}"></span>`;
}
const js = fs.readFileSync(path.join(ROOT, 'assets', 'lecture.js'), 'utf8');

const html = `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Bài giảng 1.3 Nền tảng CUDA: Compute Capability, NVIDIA Driver, CUDA Toolkit, PTX, cubin/fatbin, tương thích nhị phân, JIT và Lazy Function Finalization.">
<meta name="author" content="Biên soạn từ NVIDIA CUDA Programming Guide v13.5">
<title>${escapeHtml(docTitle)}</title>
<style>
${css}
</style>
</head>
<body id="top">
<a class="skip-link" href="#noi-dung">Bỏ qua điều hướng</a>

<div class="progress-track" aria-hidden="true"><span id="progress"></span></div>

<header class="topbar">
  <button class="menu-btn" type="button" aria-label="Mở mục lục" aria-expanded="false" aria-controls="toc">☰</button>
  <a class="brand" href="#top">
    <span class="brand-mark">CUDA</span>
    <span class="brand-sep">/</span>
    <span class="brand-text">Bài giảng 1.3 · Nền tảng CUDA</span>
  </a>
  <div class="topbar-actions">
    <span class="read-time">~${readingMinutes} phút đọc</span>
    <button class="btn-small" type="button" onclick="window.print()">In / PDF</button>
  </div>
</header>

<section class="hero">
  <div class="hero-inner">
    <div class="hero-grid">
      <div class="hero-copy">
        <div class="hero-kicker"><span class="dot"></span>NVIDIA CUDA Programming Guide · §1.3</div>
        <h1>Nền tảng <span class="accent">CUDA</span></h1>
        <p class="hero-sub">The CUDA Platform — Compute Capability, driver, toolkit, PTX, cubin/fatbin và toàn bộ cơ chế tương thích phía sau một kernel.</p>

        <div class="hero-meta">
          <div class="hero-stat"><b>${escapeHtml(duration)} phút</b><span>giảng dạy</span></div>
          <div class="hero-stat"><b>${String(sections || 1).padStart(2, '0')}</b><span>phần nội dung</span></div>
          <div class="hero-stat"><b>${figureCount}</b><span>hình minh hoạ</span></div>
          <div class="hero-stat"><b>~${readingMinutes}</b><span>phút đọc</span></div>
        </div>

        <div class="hero-actions">
          <a class="btn btn-primary" href="../bai-giang-cuda-chuong-2/studio/index.html#1-3">Học chủ động <span aria-hidden="true">→</span></a>
          <a class="btn btn-ghost" href="#sec-1">Đọc từ đầu</a>
          <button class="btn btn-ghost" type="button" onclick="window.print()">In / Lưu PDF</button>
        </div>

        <p class="hero-source">Nguồn: <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer">NVIDIA CUDA Programming Guide v13.5, §1.3</a> · Cập nhật ${escapeHtml(updated)}</p>
      </div>

      <aside class="hero-plate" aria-label="Bảng thông số bài giảng">
        <div class="plate-head">
          <span>PLATFORM PLATE</span>
          <span>§1.3</span>
        </div>
        <div class="plate-grid" aria-hidden="true">${plateCells}</div>
        <div class="plate-code">
          <span class="plate-label">BINARY TARGET</span>
          <code>compute_90 → sm_120</code>
        </div>
        <div class="plate-foot">
          <span>SECTION 1.3 / 01</span>
          <span>${escapeHtml(duration)} MIN</span>
        </div>
      </aside>
    </div>
  </div>
</section>

<div class="shell">
  <aside class="sidebar toc" id="toc" aria-label="Mục lục bài giảng">
    <div class="toc-head">Mục lục <span>${sections || 1} phần</span></div>
    ${tocHtml}
    <div class="sidebar-foot">
      <strong>Bài giảng 1.3</strong><br>
      Nền tảng CUDA · v13.5<br>
      <a href="../bai-giang-cuda-chuong-2/1-2-programming-model/index.html">← 1.2 Mô hình lập trình</a><br>
      <a href="../bai-giang-cuda-chuong-2/studio/index.html#1-3">Học chủ động →</a><br>
      <a href="../bai-giang-cuda-chuong-2/index.html">Chương 2 →</a><br>
      <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer">Xem tài liệu gốc ↗</a>
    </div>
  </aside>

  <div class="overlay" aria-hidden="true"></div>

  <main class="content">
    <article class="article-card" id="noi-dung">
${bodyHtml}
    </article>

    <footer class="doc-footer">
      <div class="footer-card">
        <div class="footer-mark">CUDA</div>
        <div>
          <strong>Bài giảng 1.3 — Nền tảng CUDA</strong>
          <p>Biên soạn từ NVIDIA CUDA Programming Guide v13.5, mục 1.3 “The CUDA platform”. Dùng cho mục đích giảng dạy.</p>
        </div>
      </div>
      <p class="license">Nội dung gốc © 2007–2026 NVIDIA Corporation &amp; affiliates. Hình ảnh được tải từ tài liệu chính thức của NVIDIA và giữ nguyên bản quyền tương ứng. Bản dịch và phần trình bày phục vụ học tập, không phải ấn phẩm chính thức của NVIDIA.</p>
    </footer>
  </main>
</div>

<a class="backtop" href="#top" aria-label="Về đầu trang">↑</a>

<script>
${js}
</script>
</body>
</html>
`;

fs.writeFileSync(OUT_FILE, html, 'utf8');

const sizeKb = (Buffer.byteLength(html, 'utf8') / 1024).toFixed(1);
console.log('Đã dựng index.html');
console.log(`  - ${sections} phần, ${toc.length} mục lục, ${figureCount} hình, ${codeCount} khối mã`);
console.log(`  - ${wordCount} từ, ~${readingMinutes} phút đọc`);
console.log(`  - ${sizeKb} KB`);
