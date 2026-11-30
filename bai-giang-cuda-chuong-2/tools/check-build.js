#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const dirs = fs
  .readdirSync(root)
  .filter((d) => /^[23]-/.test(d) && fs.statSync(path.join(root, d)).isDirectory());

for (const dir of dirs) {
  const file = path.join(root, dir, 'index.html');
  const html = fs.readFileSync(file, 'utf8');
  const checks = {
    article: html.includes('<article class="article-card"'),
    nav: html.includes('<nav class="lesson-nav"'),
    banner: html.includes('class="lesson-banner"'),
    progress: html.includes('id="progress"'),
    toc: html.includes('class="sidebar toc"'),
    figures: (html.match(/<figure class="figure/g) || []).length,
    figcaptions: (html.match(/<figcaption>/g) || []).length,
    sections: (html.match(/<h2 id="sec-/g) || []).length,
  };
  console.log(dir, JSON.stringify(checks));
}
