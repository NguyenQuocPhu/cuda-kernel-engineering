#!/usr/bin/env node
/**
 * make-exercises.js — sinh thư mục exercises/ từ solutions/.
 *
 *   node make-exercises.js
 *
 * Trong solutions/*.cu|*.cpp|*.cuh|*.h:
 *
 *   //>>>                         (hoặc  //>>> placeholder: return 0.0;)
 *   ...lời giải...
 *   //<<<
 *     -> thay bằng "// TODO: viết code ở đây" (+ placeholder để vẫn biên dịch được)
 *
 *   //>>>
 *   ...code đúng (lời giải)...
 *   //---
 *   //? ...code có lỗi (bản bài tập)...
 *   //<<<
 *     -> bản bài tập nhận các dòng "//? " (đã bỏ tiền tố) thay cho code đúng.
 *        Dùng cho lab "tìm và sửa bug".
 *
 * File khác (README, .py...) được copy nguyên. Chỉ sửa lời giải trong solutions/.
 * File này được đồng bộ từ tools/labkit/ — sửa ở đó rồi chạy tools/sync-labkit.js.
 */

'use strict';

const fs = require('fs');
const path = require('path');

const SRC = path.join(__dirname, 'solutions');
const DST = path.join(__dirname, 'exercises');

function transform(file, text) {
  const out = [];
  let mode = 'normal'; // normal | solution | exercise
  let indent = '';
  let todos = 0;
  let hasExerciseLines = false;

  for (const line of text.split('\n')) {
    const open = line.match(/^(\s*)(?:\/\/|#)>>>(?:\s*placeholder:\s*(.*))?\s*$/);
    if (mode === 'normal' && open) {
      mode = 'solution';
      indent = open[1];
      todos += 1;
      hasExerciseLines = false;
      out.push({ todo: true, indent, placeholder: open[2] || '', py: /\.(py|ps1)$/.test(file) });
      continue;
    }
    if (mode === 'solution' && /^\s*(?:\/\/|#)---\s*$/.test(line)) {
      mode = 'exercise';
      continue;
    }
    if (mode !== 'normal' && /^\s*(?:\/\/|#)<<<\s*$/.test(line)) {
      mode = 'normal';
      continue;
    }
    if (mode === 'solution') continue;
    if (mode === 'exercise') {
      const m = line.match(/^(\s*)(?:\/\/|#)\? ?(.*)$/);
      if (m) {
        // Lần đầu gặp dòng exercise: bỏ marker TODO trống của khối này.
        if (!hasExerciseLines) {
          const last = out[out.length - 1];
          if (last && last.todo) out.pop();
          hasExerciseLines = true;
        }
        out.push(m[1] + m[2]);
      }
      continue;
    }
    out.push(line);
  }
  if (mode !== 'normal') throw new Error(`${file}: thiếu //<<<`);

  const lines = [];
  for (const item of out) {
    if (typeof item === 'string') lines.push(item);
    else {
      const c = item.py ? '#' : '//';
      lines.push(`${item.indent}${c} TODO: viết code ở đây`);
      if (item.placeholder) lines.push(`${item.indent}${item.placeholder}   ${c} xóa dòng này khi đã viết xong`);
    }
  }
  return { text: lines.join('\n'), todos };
}

// ---- Bảo vệ bài làm ---------------------------------------------------------
// exercises/.generated.json ghi hash của nội dung do script sinh ra lần trước.
// Nếu file hiện tại khác hash đó, nghĩa là người học đã sửa -> KHÔNG ghi đè.
//   node make-exercises.js                 sinh lại, giữ file đã sửa
//   node make-exercises.js --reset <path>  khôi phục một file về bản gốc (path tương đối trong exercises/)
//   node make-exercises.js --force         ghi đè tất cả (mất bài làm!)
const crypto = require('crypto');
const MANIFEST = path.join(DST, '.generated.json');
const args = process.argv.slice(2);
const FORCE = args.includes('--force');
const RESET = args.includes('--reset') ? path.normalize(args[args.indexOf('--reset') + 1] || '') : null;
const hash = (buf) => crypto.createHash('sha1').update(buf).digest('hex');
let manifest = {};
try { manifest = JSON.parse(fs.readFileSync(MANIFEST, 'utf8')); } catch { manifest = {}; }
const kept = [];

// Khối đề bài = các dòng comment/trống liên tục ở đầu file (docstring """...""" với .py).
function splitHeader(rel, text) {
  const lines = text.split('\n');
  if (/\.py$/i.test(rel) && /^\s*"""/.test(lines[0] || '')) {
    let end = /^\s*""".*"""\s*$/.test(lines[0]) && lines[0].trim().length > 6 ? 0 : -1;
    for (let i = 1; end < 0 && i < lines.length; i++) if (lines[i].includes('"""')) end = i;
    if (end < 0) return { head: '', rest: text };
    return { head: lines.slice(0, end + 1).join('\n'), rest: lines.slice(end + 1).join('\n') };
  }
  const re = /\.(py|ps1)$/i.test(rel) ? /^\s*(#.*)?$/ : /^\s*(\/\/.*)?$/;
  let n = 0;
  while (n < lines.length && re.test(lines[n])) n++;
  while (n > 0 && lines[n - 1].trim() === '') n--;          // dòng trống cuối thuộc về phần còn lại
  return { head: lines.slice(0, n).join('\n'), rest: lines.slice(n).join('\n') };
}

function refreshHeader(dst, rel, content) {
  if (!/\.(cu|cuh|cpp|h|hpp|py|ps1)$/i.test(rel)) return;
  const cur = fs.readFileSync(dst, 'utf8');
  const crlf = cur.includes('\r\n');
  const a = splitHeader(rel, cur.replace(/\r\n/g, '\n'));
  const b = splitHeader(rel, content.toString('utf8'));
  if (!b.head || a.head === b.head) return;
  // rest bắt đầu bằng dòng đầu tiên sau header (có thể là dòng trống) -> luôn cần '\n' nối.
  let out = b.head + '\n' + (a.head ? a.rest : '\n' + a.rest);
  if (crlf) out = out.replace(/\n/g, '\r\n');
  fs.writeFileSync(dst, out);
  headered.push(rel.split(path.sep).join('/'));
}
const headered = [];

function writeGenerated(rel, content) {
  const dst = path.join(DST, rel);
  const key = rel.split(path.sep).join('/');
  if (RESET && path.normalize(rel) !== RESET) return;
  if (!FORCE && !RESET && fs.existsSync(dst)) {
    const cur = hash(fs.readFileSync(dst));
    const known = manifest[key];
    if ((known && cur !== known) || (!known && cur !== hash(content))) {
      // Người học đã sửa (hoặc không rõ nguồn) -> giữ bài làm, chỉ làm mới khối ĐỀ BÀI ở đầu file.
      kept.push(key);
      refreshHeader(dst, rel, content);
      return;
    }
  }
  fs.writeFileSync(dst, content);
  manifest[key] = hash(content);
}

function walk(dir, rel = '') {
  for (const entry of fs.readdirSync(path.join(dir, rel), { withFileTypes: true })) {
    const r = path.join(rel, entry.name);
    // Bỏ qua sản phẩm build và cache: không thuộc về đề bài.
    if (/^(__pycache__|bin|obj)$/.test(entry.name) || /\.(dll|so|exe|obj|o|lib|exp|pdb|ilk|nsys-rep|ncu-rep)$/i.test(entry.name)) {
      continue;
    }
    if (entry.isDirectory()) {
      fs.mkdirSync(path.join(DST, r), { recursive: true });
      walk(dir, r);
      continue;
    }
    if (!/\.(cu|cuh|cpp|h|hpp|py|ps1)$/.test(entry.name)) {
      writeGenerated(r, fs.readFileSync(path.join(dir, r)));   // copy nguyên byte
      continue;
    }
    const text = fs.readFileSync(path.join(dir, r), 'utf8').replace(/\r\n/g, '\n');
    const { text: ex, todos } = transform(r, text);
    writeGenerated(r, Buffer.from(ex, 'utf8'));
    if (todos && !RESET) console.log(`${r.padEnd(28)} ${todos} TODO`);
  }
}

fs.mkdirSync(DST, { recursive: true });
walk(SRC);
fs.writeFileSync(MANIFEST, JSON.stringify(manifest, null, 2));
if (RESET) console.log(`reset: ${RESET}`);
if (kept.length) console.log(`giu nguyen ${kept.length} file da sua: ${kept.join(', ')}`);
if (headered.length) console.log(`cap nhat de bai (giu code) : ${headered.join(', ')}`);
