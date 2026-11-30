#!/usr/bin/env node
/**
 * build.js — dựng một bài giảng HTML trong bộ Chương 2.
 *
 *   node tools/build.js 2-1-intro-cuda-cpp
 *
 * Đọc bai-giang.md + lecture.json, nhúng CSS/JS dùng chung,
 * ghi index.html vào thư mục bài giảng.
 */

'use strict';

const fs = require('fs');
const path = require('path');

const folder = process.argv[2];
if (!folder) {
  console.error('Dùng: node tools/build.js <thư-mục-bài>');
  process.exit(1);
}

const ROOT = path.resolve(__dirname, '..');
const LECTURE = path.join(ROOT, folder);
const config = JSON.parse(fs.readFileSync(path.join(LECTURE, 'lecture.json'), 'utf8'));
const mdPath = path.join(LECTURE, 'bai-giang.md');

let md = fs.readFileSync(mdPath, 'utf8').replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');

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
    if (cells.length >= 2) meta[cells[0].replace(/\*\*/g, '').trim()] = cells[1];
  }
  lines.splice(metaStart, metaEnd - metaStart);
  md = lines.join('\n');
}

const titleMatch = md.match(/^#\s+(.+)$/m);
let docTitle = config.title || folder;
if (titleMatch) {
  docTitle = titleMatch[1].trim();
  md = md.replace(titleMatch[0], '');
}

const manualTocStart = md.indexOf('## Mục lục');
const firstSection = md.indexOf('## 1. Mục tiêu học tập');
if (manualTocStart !== -1 && firstSection > manualTocStart) {
  md = md.slice(0, manualTocStart) + md.slice(firstSection);
}

const sourceUrl = (meta['URL gốc'] || config.sourceUrl || '').trim();
const updated = (meta['Biên soạn'] || '22/11/2026').trim();
const durationMatch = (config.duration || meta['Thời lượng gợi ý'] || '90').match(/\d+/);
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

  text = text.replace(/`([^`]+)`/g, (match, code) => {
    stash.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0001${stash.length - 1}\u0002`;
  });

  text = escapeHtml(text);

  text = text.replace(
    /\[([^\]]+)\]\(([^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );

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

let sections = 0;
const toc = [];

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
    toc.push({ id, number, title: headingText });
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

/* ------------------------------------------------------------ md parser */

function splitRow(row) {
  return row
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

function figureClass(src) {
  const base = path.basename(src);
  const map = config.figureClasses || {};
  return map[base] ? ' ' + map[base] : '';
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

    if (/^\s*-{3,}\s*$/.test(line)) {
      i += 1;
      continue;
    }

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
        output.push('<div class="table-wrap"><pre><code>Sơ đồ Mermaid (xem bản Markdown).</code></pre></div>');
        continue;
      }

      const code = codeLines.join('\n');
      const label =
        { bash: 'Bash', sh: 'Shell', cpp: 'C++', c: 'C', text: 'Sơ đồ', python: 'Python', py: 'Python' }[lang] ||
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

    const heading = line.match(/^(#{2,4})\s+(.+)$/);
    if (heading) {
      output.push(renderHeading(heading[1].length, heading[2]));
      i += 1;
      continue;
    }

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

    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const result = parseList(sourceLines, i, (line.match(/^(\s*)/) || ['', ''])[1].length);
      output.push(result.html);
      i = result.next;
      continue;
    }

    const imageMatch = line.trim().match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
    if (imageMatch) {
      const alt = imageMatch[1];
      const src = imageMatch[2];
      i += 1;

      // Cho phép một dòng trống giữa ảnh và chú thích.
      let captionIndex = i;
      while (captionIndex < sourceLines.length && !sourceLines[captionIndex].trim()) {
        captionIndex += 1;
      }

      let caption = '';
      if (captionIndex < sourceLines.length) {
        const next = sourceLines[captionIndex].trim();
        if (/^\*[^*].*\*$/.test(next)) {
          caption = next.replace(/^\*/, '').replace(/\*$/, '');
          i = captionIndex + 1;
        }
      }

      output.push(`<figure class="figure${figureClass(src)}">
  <div class="figure-media">
    <a href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer">
      <img src="${escapeHtml(src)}" alt="${escapeHtml(alt)}" loading="lazy" decoding="async">
    </a>
  </div>
  ${caption ? `<figcaption>${inline(caption)}</figcaption>` : ''}
</figure>`);
      continue;
    }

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

const plain = md
  .replace(/```[\s\S]*?```/g, ' ')
  .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
  .replace(/\[[^\]]*\]\([^)]*\)/g, ' ')
  .replace(/[#>*_`|~-]/g, ' ')
  .replace(/https?:\/\/\S+/g, ' ');
const wordCount = plain.split(/\s+/).filter(Boolean).length;
const readingMinutes = Math.max(1, Math.round(wordCount / 220));
const figureCount = (md.match(/^!\[/gm) || []).length;
const codeCount = Math.ceil((md.match(/^```/gm) || []).length / 2);

const tocHtml = `<div class="toc-group">
  <div class="toc-group-label">${config.section} · ${config.title}</div>
${toc
  .map(
    (item) =>
      `  <a href="#${item.id}"><span class="n">${String(item.number).padStart(2, '0')}</span><span>${escapeHtml(
        item.title.replace(/`/g, '')
      )}</span></a>`
  )
  .join('\n')}
</div>`;

const css =
  fs.readFileSync(path.join(ROOT, 'assets', 'fonts.css'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(ROOT, 'assets', 'lecture.css'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(ROOT, 'assets', 'chapter.css'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(ROOT, 'assets', 'lab-runner.css'), 'utf8');
const js =
  fs.readFileSync(path.join(ROOT, 'assets', 'lecture.js'), 'utf8') +
  '\n' +
  fs.readFileSync(path.join(ROOT, 'assets', 'lab-runner.js'), 'utf8');

function navCard(item, direction) {
  if (!item) return '<span class="lesson-nav-card empty" aria-hidden="true"></span>';
  const isNext = direction === 'next';
  const arrow = isNext ? '→' : '←';
  const label = isNext
    ? config.nextLabel || 'Bài tiếp theo'
    : config.prevLabel || 'Bài trước';
  return `<a class="lesson-nav-card ${direction}" href="${item.href}">
  <small>${label}</small>
  <strong>${isNext ? '' : `<span class="arrow">${arrow}</span>`}${inline(item.title)}${
    isNext ? ` <span class="arrow">${arrow}</span>` : ''
  }</strong>
</a>`;
}

const courseHref = config.courseHref || '../index.html';
const courseLabel = config.courseLabel || 'Chương 2 · Lập trình GPU trong CUDA';
const studioHref = `../studio/index.html#${config.section.replace('.', '-')}`;
const indexLabel = config.index
  ? `Bài ${String(config.index).padStart(2, '0')} / ${String(config.total || 7).padStart(2, '0')}`
  : '';

const plateIndex = Number(config.index || 1);
const plateFootLeft =
  config.plateFoot ||
  (config.index
    ? `BLOCK ${String(plateIndex).padStart(2, '0')} / ${String(config.total || 7).padStart(2, '0')}`
    : `SECTION ${config.section}`);
const plateRow = (plateIndex - 1) % 8;
const plateCol = ((plateIndex - 1) % 4) * 3;
const plateOn = new Set([
  plateRow * 12 + plateCol,
  plateRow * 12 + plateCol + 1,
  (plateRow + 1) * 12 + plateCol,
  (plateRow + 1) * 12 + plateCol + 1,
]);
let plateCells = '';
for (let cell = 0; cell < 96; cell += 1) {
  plateCells += `<span class="plate-cell${plateOn.has(cell) ? ' on' : ''}"></span>`;
}

const html = `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="${escapeHtml(config.heroSub || docTitle)}">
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
  <a class="brand" href="${courseHref}">
    <span class="brand-mark">CUDA</span>
    <span class="brand-sep">/</span>
    <span class="brand-text">${escapeHtml(config.brand || config.title)}</span>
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
        <div class="hero-kicker"><span class="dot"></span>${escapeHtml(
          config.kicker || 'NVIDIA CUDA PROGRAMMING GUIDE'
        )}</div>
        <h1>${config.heroTitle || escapeHtml(config.title)}</h1>
        <p class="hero-sub">${escapeHtml(config.heroSub || '')}</p>

        <div class="hero-meta">
          <div class="hero-stat"><b>${escapeHtml(duration)} phút</b><span>giảng dạy</span></div>
          <div class="hero-stat"><b>${String(sections).padStart(2, '0')}</b><span>phần nội dung</span></div>
          <div class="hero-stat"><b>${figureCount}</b><span>hình minh hoạ</span></div>
          <div class="hero-stat"><b>~${readingMinutes}</b><span>phút đọc</span></div>
        </div>

        <div class="hero-actions">
          <a class="btn btn-primary" href="${studioHref}">Học chủ động <span aria-hidden="true">→</span></a>
          <a class="btn btn-ghost" href="#sec-1">Đọc từ đầu</a>
          <button class="btn btn-ghost" type="button" onclick="window.print()">In / Lưu PDF</button>
        </div>

        <p class="hero-source">Nguồn: <a href="${escapeHtml(
          sourceUrl
        )}" target="_blank" rel="noopener noreferrer">NVIDIA CUDA Programming Guide v13.5, §${
          config.section
        }</a> · Cập nhật ${escapeHtml(updated)}</p>
      </div>

      <aside class="hero-plate" aria-label="Bảng thông số bài giảng">
        <div class="plate-head">
          <span>${escapeHtml(config.plateHead || 'EXECUTION PLATE')}</span>
          <span>§${config.section}</span>
        </div>
        <div class="plate-grid" aria-hidden="true">${plateCells}</div>
        <div class="plate-code">
          <span class="plate-label">${escapeHtml(config.plateLabel || 'KERNEL LAUNCH')}</span>
          <code>${escapeHtml(config.plateCode || 'kernel<<<grid, block>>>(A, B, C);')}</code>
        </div>
        <div class="plate-foot">
          <span>${escapeHtml(plateFootLeft)}</span>
          <span>${escapeHtml(duration)} MIN</span>
        </div>
      </aside>
    </div>
  </div>
</section>

<div class="shell">
  <aside class="sidebar toc" id="toc" aria-label="Mục lục bài giảng">
    <div class="toc-head">Mục lục <span>${sections} phần</span></div>
    ${tocHtml}
    <div class="sidebar-foot">
      <strong>${escapeHtml(courseLabel)}</strong><br>
      <a href="${studioHref}">Học chủ động →</a><br>
      <a href="${courseHref}">← Mục lục chương</a><br>
      <a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer">Tài liệu gốc ↗</a>
    </div>
  </aside>

  <div class="overlay" aria-hidden="true"></div>

  <main class="content">
    <article class="article-card" id="noi-dung">
      <div class="lesson-banner">
        <a href="${courseHref}">← ${escapeHtml(courseLabel)}</a>
        ${indexLabel ? `<span class="lesson-count">${indexLabel}</span>` : ''}
      </div>
${bodyHtml}
<nav class="lesson-nav" aria-label="Chuyển bài giảng">
${navCard(config.prev, 'prev')}
${navCard(config.next, 'next')}
</nav>
    </article>

    <footer class="doc-footer">
      <div class="footer-card">
        <div class="footer-mark">CUDA</div>
        <div>
          <strong>Bài giảng ${config.section} — ${escapeHtml(config.title)}</strong>
          <p>Biên soạn từ NVIDIA CUDA Programming Guide v13.5, mục ${config.section}. Dùng cho mục đích giảng dạy.</p>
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

fs.writeFileSync(path.join(LECTURE, 'index.html'), html, 'utf8');
console.log(
  `${folder}: ${sections} phần, ${figureCount} hình, ${codeCount} khối mã, ${wordCount} từ (~${readingMinutes} phút)`
);
