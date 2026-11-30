#!/usr/bin/env node
/**
 * extract.js — trích văn bản dễ đọc từ trang HTML của NVIDIA docs.
 *   node tools/extract.js 2-1-intro-cuda-cpp
 * Ghi ra data/source.txt (giữ tiêu đề, code, bảng, vị trí ảnh).
 */

'use strict';

const fs = require('fs');
const path = require('path');

const folder = process.argv[2];
if (!folder) {
  console.error('Dùng: node tools/extract.js <thư-mục-bài>');
  process.exit(1);
}

const root = path.resolve(__dirname, '..');
const htmlPath = path.join(root, folder, 'data', 'source.html');
let html = fs.readFileSync(htmlPath, 'utf8');

const article = html.match(/<article[^>]*class="[^"]*bd-article[^"]*"[^>]*>([\s\S]*?)<\/article>/i);
if (article) html = article[1];

html = html
  .replace(/<script[\s\S]*?<\/script>/gi, '')
  .replace(/<style[\s\S]*?<\/style>/gi, '')
  .replace(/<!--[\s\S]*?-->/g, '');

const codeBlocks = [];
html = html.replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (match, code) => {
  codeBlocks.push(decode(strip(code)).replace(/^\n+|\n+$/g, ''));
  return `\n\n@@CODE${codeBlocks.length - 1}@@\n\n`;
});

const tables = [];
html = html.replace(/<table[^>]*>([\s\S]*?)<\/table>/gi, (match, table) => {
  const rows = [];
  const rowMatches = table.match(/<tr[^>]*>([\s\S]*?)<\/tr>/gi) || [];
  rowMatches.forEach((row) => {
    const cells = [];
    const cellMatches = row.match(/<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/gi) || [];
    cellMatches.forEach((cell) => {
      cells.push(decode(strip(cell.replace(/<br\s*\/?>/gi, ' '))).replace(/\s+/g, ' ').trim());
    });
    if (cells.length) rows.push(cells.join(' | '));
  });
  tables.push(rows.join('\n'));
  return `\n\n@@TABLE${tables.length - 1}@@\n\n`;
});

html = html
  .replace(/<h([1-6])[^>]*>([\s\S]*?)<\/h\1>/gi, (match, level, text) => {
    const clean = decode(strip(text)).replace(/\s+/g, ' ').replace(/#$/, '').trim();
    return `\n\n${'#'.repeat(Number(level))} ${clean}\n\n`;
  })
  .replace(/<li[^>]*>/gi, '\n- ')
  .replace(/<img[^>]+src="([^"]+)"[^>]*>/gi, '\n\n[IMAGE: $1]\n\n')
  .replace(/<br\s*\/?>/gi, '\n')
  .replace(/<\/(p|div|section|article|tr|ul|ol|dl|dd|dt|figure|figcaption)>/gi, '\n')
  .replace(/<[^>]+>/g, '');

html = decode(html)
  .replace(/\u00a0/g, ' ')
  .replace(/[ \t]+\n/g, '\n')
  .replace(/\n{3,}/g, '\n\n')
  .trim();

codeBlocks.forEach((code, index) => {
  html = html.replace(`@@CODE${index}@@`, '```\n' + code + '\n```');
});
tables.forEach((table, index) => {
  html = html.replace(`@@TABLE${index}@@`, table);
});

const title = (html.match(/^#\s+(.+)$/m) || [])[1] || folder;
const output = `# ${title}\n\nNguồn: ${folder}/data/source.html\n\n${html}\n`;

fs.writeFileSync(path.join(root, folder, 'data', 'source.txt'), output, 'utf8');
console.log(`${folder}: ${output.split(/\s+/).length} từ → data/source.txt`);

function strip(value) {
  return value.replace(/<[^>]+>/g, '');
}

function decode(value) {
  return value
    .replace(/&nbsp;/g, ' ')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/&#(\d+);/g, (m, code) => String.fromCharCode(Number(code)))
    .replace(/&[a-z]+;/gi, ' ');
}
