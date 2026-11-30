#!/usr/bin/env node
'use strict';

/**
 * Tải font Google Fonts (woff2) về assets/fonts và sinh assets/fonts.css.
 * Chỉ tải subset latin + vietnamese để nhẹ.
 */

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const fontDir = path.join(root, 'assets', 'fonts');
fs.mkdirSync(fontDir, { recursive: true });

const cssUrl =
  'https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400..700&family=Newsreader:ital,opsz,wght@0,6..72,400..700;1,6..72,400..700&family=JetBrains+Mono:wght@400..600&display=swap';

const ua =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

function slug(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

async function main() {
  const response = await fetch(cssUrl, { headers: { 'User-Agent': ua } });
  if (!response.ok) throw new Error(`Google Fonts HTTP ${response.status}`);
  const css = await response.text();

  const blocks = css.split('/*').slice(1);
  const faces = [];

  for (const block of blocks) {
    const label = block.split('*/')[0].trim();
    if (!['latin', 'vietnamese'].includes(label)) continue;

    const family = (block.match(/font-family: '([^']+)'/) || [])[1];
    const style = (block.match(/font-style: ([^;]+)/) || [])[1];
    const weight = (block.match(/font-weight: ([^;]+)/) || [])[1];
    const url = (block.match(/url\((https:\/\/[^)]+)\)/) || [])[1];
    const range = (block.match(/unicode-range: ([^;]+)/) || [])[1];
    if (!family || !url) continue;
    faces.push({ family, style, weight, url, range, label });
  }

  const lines = [];
  for (const face of faces) {
    const name = `${slug(face.family)}-${slug(face.style)}-${face.label}.woff2`;
    const dest = path.join(fontDir, name);
    if (!fs.existsSync(dest)) {
      const font = await fetch(face.url, { headers: { 'User-Agent': ua } });
      if (!font.ok) throw new Error(`Font HTTP ${font.status}: ${face.url}`);
      fs.writeFileSync(dest, Buffer.from(await font.arrayBuffer()));
    }
    lines.push(`@font-face {
  font-family: '${face.family}';
  font-style: ${face.style};
  font-weight: ${face.weight};
  font-display: swap;
  src: url('../assets/fonts/${name}') format('woff2');
  unicode-range: ${face.range};
}`);
    console.log(`${face.family} ${face.style} ${face.weight} [${face.label}] → ${name}`);
  }

  // Be Vietnam Pro không có variable font trên Google Fonts → tải từng weight.
  const bvpUrl =
    'https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap';
  const bvpResponse = await fetch(bvpUrl, { headers: { 'User-Agent': ua } });
  const bvpCss = await bvpResponse.text();
  const bvpBlocks = bvpCss.split('/*').slice(1);
  let bvpCount = 0;

  for (const block of bvpBlocks) {
    const label = block.split('*/')[0].trim();
    if (!['latin', 'vietnamese'].includes(label)) continue;

    const family = (block.match(/font-family: '([^']+)'/) || [])[1];
    const style = (block.match(/font-style: ([^;]+)/) || [])[1];
    const weight = (block.match(/font-weight: ([^;]+)/) || [])[1];
    const url = (block.match(/url\((https:\/\/[^)]+)\)/) || [])[1];
    const range = (block.match(/unicode-range: ([^;]+)/) || [])[1];
    if (family !== 'Be Vietnam Pro' || !url) continue;

    const name = `be-vietnam-pro-${weight}-${label}.woff2`;
    const dest = path.join(fontDir, name);
    if (!fs.existsSync(dest)) {
      const font = await fetch(url, { headers: { 'User-Agent': ua } });
      if (!font.ok) throw new Error(`Font HTTP ${font.status}: ${url}`);
      fs.writeFileSync(dest, Buffer.from(await font.arrayBuffer()));
    }
    lines.push(`@font-face {
  font-family: '${family}';
  font-style: ${style};
  font-weight: ${weight};
  font-display: swap;
  src: url('../assets/fonts/${name}') format('woff2');
  unicode-range: ${range};
}`);
    bvpCount += 1;
    console.log(`${family} ${weight} [${label}] → ${name}`);
  }

  fs.writeFileSync(path.join(root, 'assets', 'fonts.css'), lines.join('\n\n') + '\n', 'utf8');
  console.log(`\n${faces.length + bvpCount} font faces → assets/fonts.css`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
