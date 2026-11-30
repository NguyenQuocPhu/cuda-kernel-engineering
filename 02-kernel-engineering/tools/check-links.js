#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const dirs = [
  '.',
  'studio',
  '1-2-programming-model',
  ...fs
    .readdirSync(root)
    .filter((d) => /^[23]-/.test(d) && fs.statSync(path.join(root, d)).isDirectory()),
];

let failed = false;

for (const dir of dirs) {
  const file = path.join(root, dir, 'index.html');
  if (!fs.existsSync(file)) continue;

  const html = fs.readFileSync(file, 'utf8');
  const refs = [...html.matchAll(/(?:href|src)="([^"]+)"/g)]
    .map((m) => m[1])
    .filter((u) => !u.startsWith('#') && !u.startsWith('http') && !u.startsWith('mailto'));

  const broken = [];
  for (const ref of [...new Set(refs)]) {
    const clean = ref.split('#')[0].split('?')[0];
    if (!clean) continue;
    const target = path.resolve(path.dirname(file), clean);
    if (!fs.existsSync(target)) broken.push(ref);
  }

  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map((m) => m[1]);
  const duplicates = [...new Set(ids.filter((id, index) => ids.indexOf(id) !== index))];

  if (broken.length || duplicates.length) failed = true;
  console.log(
    `${dir}: broken=${broken.length ? broken.join(', ') : 'none'} | duplicated_ids=${
      duplicates.length ? duplicates.join(', ') : 'none'
    }`
  );
}

process.exit(failed ? 1 : 0);
