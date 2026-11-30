#!/usr/bin/env node
/**
 * sync-labkit.js — đồng bộ bộ công cụ lab vào mọi thư mục `labs/`.
 *
 *   node tools/sync-labkit.js
 *
 * Copy từ tools/labkit/:
 *   build.ps1, build.sh, make-exercises.js  -> <bài>/labs/
 *   common.cuh, cpu_common.h                -> <bài>/labs/solutions/
 * rồi chạy make-exercises.js trong từng thư mục để sinh lại exercises/.
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const ROOT = path.resolve(__dirname, '..');
const KIT = path.join(__dirname, 'labkit');

const labDirs = fs
  .readdirSync(ROOT, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .map((d) => path.join(ROOT, d.name, 'labs'))
  .filter((p) => fs.existsSync(path.join(p, 'solutions')));

for (const dir of labDirs) {
  for (const f of ['build.ps1', 'build.sh', 'make-exercises.js']) {
    fs.copyFileSync(path.join(KIT, f), path.join(dir, f));
  }
  for (const f of ['common.cuh', 'cpu_common.h']) {
    fs.copyFileSync(path.join(KIT, f), path.join(dir, 'solutions', f));
  }
  console.log(`== ${path.relative(ROOT, dir)}`);
  execFileSync(process.execPath, [path.join(dir, 'make-exercises.js')], { stdio: 'inherit' });
}

// Project (vd. project-minillm/): có solutions/ trực tiếp, build.ps1 riêng.
const projectDirs = fs
  .readdirSync(ROOT, { withFileTypes: true })
  .filter((d) => d.isDirectory() && d.name.startsWith('project-'))
  .map((d) => path.join(ROOT, d.name))
  .filter((p) => fs.existsSync(path.join(p, 'solutions')));

for (const dir of projectDirs) {
  fs.copyFileSync(path.join(KIT, 'make-exercises.js'), path.join(dir, 'make-exercises.js'));
  fs.copyFileSync(path.join(KIT, 'common.cuh'), path.join(dir, 'solutions', 'common.cuh'));
  console.log(`== ${path.relative(ROOT, dir)}`);
  execFileSync(process.execPath, [path.join(dir, 'make-exercises.js')], { stdio: 'inherit' });
}
