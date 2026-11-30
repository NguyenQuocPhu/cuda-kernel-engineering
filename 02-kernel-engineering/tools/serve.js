#!/usr/bin/env node
'use strict';

/**
 * Server cục bộ: phục vụ bài giảng + "lab runner" (soạn và chạy lab ngay trong trang).
 *   node tools/serve.js
 *   → http://127.0.0.1:4173/
 *
 * API (chỉ nhận request từ chính máy này, kèm header X-Lab-Runner: 1):
 *   GET  /api/ping
 *   GET  /api/labs?lecture=2-3-simt-kernels         danh sách file + mục chạy
 *   GET  /api/file?lecture=..&path=..&src=exercises  đọc file (src = exercises | solutions)
 *   PUT  /api/file   {lecture, path, content}        lưu file (chỉ trong exercises/)
 *   POST /api/reset  {lecture, path}                 khôi phục file về bản gốc
 *   POST /api/run    {lecture, target, src, flags}   build + chạy, stream kết quả
 *   POST /api/stop                                   dừng lần chạy hiện tại
 */

const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn, spawnSync } = require('child_process');

const root = path.resolve(__dirname, '..');
const port = Number(process.env.PORT || 4173);

const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.md': 'text/markdown; charset=utf-8',
  '.cu': 'text/plain; charset=utf-8',
  '.cuh': 'text/plain; charset=utf-8',
  '.cpp': 'text/plain; charset=utf-8',
  '.h': 'text/plain; charset=utf-8',
  '.py': 'text/plain; charset=utf-8',
  '.ps1': 'text/plain; charset=utf-8',
  '.sh': 'text/plain; charset=utf-8'
};

const EDITABLE = /\.(cu|cuh|cpp|h|hpp|py|ps1)$/i;
const PROJECT_TARGETS = [
  { id: 'test', label: 'Build + test từng kernel', args: ['test'] },
  { id: 'check-gpu', label: 'Build + check gpu', args: ['random:tiny', '--backend', 'gpu', '--mode', 'check'] },
  { id: 'check-gpu-q8', label: 'Build + check gpu-q8', args: ['random:tiny', '--backend', 'gpu-q8', '--mode', 'check'] },
  { id: 'check-cpu-q8', label: 'Build + check cpu-q8', args: ['random:tiny', '--backend', 'cpu-q8', '--mode', 'check'] },
  { id: 'bench', label: 'Build + bench (medium, gpu-q8, graph)', args: ['random:medium', '--backend', 'gpu-q8', '--graph', '1', '--mode', 'bench', '-n', '64'] },
  { id: 'generate', label: 'Build + sinh truyện (stories15M)', args: ['models/stories15M.bin', '-z', 'models/tokenizer.bin', '--backend', 'gpu', '-n', '200'] }
];

// ---------------------------------------------------------------- helpers
function lectureRoot(lecture) {
  if (typeof lecture !== 'string' || !/^(\d-\d-[a-z0-9-]+|project-[a-z0-9-]+)$/.test(lecture)) return null;
  const dir = path.join(root, lecture);
  const labRoot = lecture.startsWith('project-') ? dir : path.join(dir, 'labs');
  return fs.existsSync(path.join(labRoot, 'solutions')) ? labRoot : null;
}

// Đường dẫn an toàn bên trong <labRoot>/<src>.
function safePath(labRoot, src, rel) {
  if (!['exercises', 'solutions'].includes(src) || typeof rel !== 'string') return null;
  const base = path.join(labRoot, src);
  const file = path.resolve(base, rel);
  return file.startsWith(base + path.sep) ? file : null;
}

function listFiles(dir, rel = '') {
  const out = [];
  if (!fs.existsSync(path.join(dir, rel))) return out;
  for (const e of fs.readdirSync(path.join(dir, rel), { withFileTypes: true })) {
    const r = rel ? `${rel}/${e.name}` : e.name;
    if (e.isDirectory()) out.push(...listFiles(dir, r));
    else if (EDITABLE.test(e.name)) out.push(r);
  }
  return out;
}

function targetsFor(lecture, labRoot) {
  if (lecture.startsWith('project-')) return PROJECT_TARGETS.map(({ id, label }) => ({ id, label }));
  const sol = path.join(labRoot, 'solutions');
  const t = [];
  for (const e of fs.readdirSync(sol, { withFileTypes: true })) {
    if (e.isFile() && /^lab.*\.(cu|cpp|py)$/.test(e.name)) t.push({ id: e.name, label: e.name });
    if (e.isDirectory() && /^lab/.test(e.name)) {
      if (fs.existsSync(path.join(sol, e.name, 'build.ps1'))) t.push({ id: `${e.name}/build.ps1`, label: `${e.name}/build.ps1` });
      else if (fs.existsSync(path.join(sol, e.name, 'run.py'))) t.push({ id: `${e.name}/run.py`, label: `${e.name}/run.py` });
    }
  }
  return t.sort((a, b) => a.id.localeCompare(b.id));
}

class HttpError extends Error {
  constructor(code, msg) { super(msg); this.code = code; }
}

function readBody(req, limit = 2 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    let size = 0;
    let tooBig = false;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) tooBig = true;   // đọc tiếp cho hết rồi trả 413, không cắt kết nối
      else chunks.push(c);
    });
    req.on('end', () => {
      if (tooBig) return reject(new HttpError(413, 'file quá lớn (tối đa 2 MB)'));
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')); }
      catch (e) { reject(new HttpError(400, 'JSON không hợp lệ')); }
    });
  });
}

// Cờ biên dịch: chỉ ký tự an toàn, và chặn các cờ đổi file thực thi/đường dẫn output
// (vd. -ccbin chỉ định "host compiler" = chạy một exe bất kỳ).
function badFlags(flags) {
  if (!/^[\w\-=:,./ ]{1,200}$/.test(flags)) return 'cờ biên dịch chứa ký tự không cho phép';
  const deny = /(^|\s)(-ccbin|--compiler-bindir|-o|--output-file|-odir|--output-directory|-run|--run|-include|--pre-include|-l\S*|-L\S*|\/Fe\S*|\/Fo\S*|\/link)(?=\s|=|$)/i;
  if (deny.test(flags)) return 'cờ này bị chặn (đổi trình biên dịch, đường dẫn output hoặc link thêm thư viện)';
  return null;
}

function json(res, code, obj) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(obj));
}

const PWSH = (() => {
  const r = spawnSync('pwsh', ['-NoProfile', '-Command', '$PSVersionTable.PSVersion.Major'], { encoding: 'utf8' });
  return r.status === 0 ? 'pwsh' : 'powershell';
})();
const PYTHON = process.env.LAB_PYTHON || (spawnSync('py', ['-3.11', '-c', 'import torch'], { encoding: 'utf8' }).status === 0 ? ['py', '-3.11'] : ['python']);

// ---------------------------------------------------------------- run
let current = null;   // { child, lecture }

// Trả về danh sách bước [{cmd, args, cwd}] cho một mục chạy.
function plan(lecture, labRoot, target, src, flags) {
  const ps = (file, extra) => ({ cmd: PWSH, args: ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', file, ...extra] });
  if (lecture.startsWith('project-')) {
    const t = PROJECT_TARGETS.find((x) => x.id === target);
    if (!t) return null;
    return [
      { ...ps(path.join(labRoot, 'build.ps1'), ['-Src', src]), cwd: labRoot },
      { cmd: path.join(labRoot, 'bin', src, 'minillm.exe'), args: t.args, cwd: labRoot }
    ];
  }
  if (!targetsFor(lecture, labRoot).some((t) => t.id === target)) return null;
  const srcDir = path.join(labRoot, src);
  if (/\.(cu|cpp)$/.test(target)) {
    const extra = ['-Src', src, '-Lab', path.basename(target).replace(/\.(cu|cpp)$/, ''), '-Run'];
    if (flags) extra.push('-Flags', flags, '-Out', 'custom');
    return [{ ...ps(path.join(labRoot, 'build.ps1'), extra), cwd: labRoot }];
  }
  if (target.endsWith('/build.ps1')) {
    const dir = path.join(srcDir, path.dirname(target));
    return [{ ...ps(path.join(dir, 'build.ps1'), []), cwd: dir }];
  }
  if (target.endsWith('.py')) {
    const dir = path.join(srcDir, path.dirname(target));
    const steps = [];
    for (const f of fs.readdirSync(dir)) {
      if (f.endsWith('.cu')) {   // lab gọi kernel qua DLL: build DLL trước
        const name = f.replace(/\.cu$/, '');
        steps.push({ cmd: 'nvcc', args: ['-O3', '-arch=native', '-shared', '-Xcompiler', '/utf-8', '-o', `${name}.dll`, f], cwd: dir });
      }
    }
    steps.push({ cmd: PYTHON[0], args: [...PYTHON.slice(1), path.basename(target)], cwd: dir });
    return steps;
  }
  return null;
}

async function runSteps(res, steps) {
  res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' });
  const started = Date.now();
  let code = 0;
  for (const s of steps) {
    res.write(`$ ${path.basename(s.cmd)} ${s.args.join(' ')}\n`);
    code = await new Promise((resolve) => {
      const child = spawn(s.cmd, s.args, {
        cwd: s.cwd,
        stdio: ['ignore', 'pipe', 'pipe'],   // lab không đọc stdin
        env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1', NO_COLOR: '1' },
        windowsHide: true
      });
      current = { child };
      let done = false;
      const finish = (c) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve(c === null || c === undefined ? -1 : c);
      };
      const timer = setTimeout(() => {
        res.write('\n[quá 10 phút — dừng]\n');
        spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F']);
        finish(-1);
      }, 10 * 60 * 1000);
      // Bỏ mã màu ANSI (ptxas, pwsh) để khung kết quả sạch.
      const write = (d) => res.write(d.toString('utf8').replace(/\x1b\[[0-9;?]*[A-Za-z]/g, ''));
      child.stdout.on('data', write);
      child.stderr.on('data', write);
      child.on('error', (e) => { res.write(`\n[không chạy được ${s.cmd}: ${e.message}]\n`); finish(-1); });
      child.on('close', finish);
      // Tiến trình cháu (vd. vctip.exe, mspdbsrv.exe do cl.exe sinh ra) có thể giữ ống
      // stdout mở rất lâu sau khi tiến trình chính đã thoát -> 'close' không đến.
      // Vì vậy kết thúc theo 'exit', chờ thêm chút để đọc nốt output.
      child.on('exit', (c) => setTimeout(() => finish(c), 1500));
    });
    if (code !== 0) break;
  }
  current = null;
  res.end(`\n[xong · exit ${code} · ${((Date.now() - started) / 1000).toFixed(1)} s]\n`);
}

// ---------------------------------------------------------------- api
async function api(req, res, url) {
  // Chống trang web lạ gọi API: chỉ chấp nhận host cục bộ + header riêng (header lạ
  // buộc trình duyệt preflight CORS, mà server không bao giờ cho phép origin khác).
  const host = String(req.headers.host || '');
  if (!/^(127\.0\.0\.1|localhost):\d+$/.test(host) || req.headers['x-lab-runner'] !== '1') {
    return json(res, 403, { error: 'forbidden' });
  }
  const q = url.searchParams;
  try {
    if (url.pathname === '/api/ping') return json(res, 200, { ok: true, busy: !!current });

    if (url.pathname === '/api/labs' && req.method === 'GET') {
      const lecture = q.get('lecture');
      const labRoot = lectureRoot(lecture);
      if (!labRoot) return json(res, 404, { error: 'không có lab cho bài này' });
      const ex = listFiles(path.join(labRoot, 'exercises'));
      const order = (f) => (/^(common\.cuh|cpu_common\.h)$/.test(f) ? 1 : 0);
      return json(res, 200, {
        lecture,
        files: ex.sort((a, b) => order(a) - order(b) || a.localeCompare(b)),
        targets: targetsFor(lecture, labRoot)
      });
    }

    if (url.pathname === '/api/file' && req.method === 'GET') {
      const labRoot = lectureRoot(q.get('lecture'));
      const file = labRoot && safePath(labRoot, q.get('src') || 'exercises', q.get('path'));
      if (!file || !fs.existsSync(file)) return json(res, 404, { error: 'không tìm thấy file' });
      return json(res, 200, { content: fs.readFileSync(file, 'utf8') });
    }

    if (url.pathname === '/api/file' && req.method === 'PUT') {
      const b = await readBody(req);
      const labRoot = lectureRoot(b.lecture);
      const file = labRoot && safePath(labRoot, 'exercises', b.path);
      if (!file || !EDITABLE.test(file) || typeof b.content !== 'string') return json(res, 400, { error: 'không lưu được' });
      fs.writeFileSync(file, b.content);
      return json(res, 200, { ok: true });
    }

    if (url.pathname === '/api/reset' && req.method === 'POST') {
      const b = await readBody(req);
      const labRoot = lectureRoot(b.lecture);
      const file = labRoot && safePath(labRoot, 'exercises', b.path);
      if (!file) return json(res, 400, { error: 'đường dẫn không hợp lệ' });
      const r = spawnSync(process.execPath, [path.join(labRoot, 'make-exercises.js'), '--reset', path.relative(path.join(labRoot, 'exercises'), file)], { encoding: 'utf8' });
      return json(res, r.status === 0 ? 200 : 500, { ok: r.status === 0, log: r.stdout + r.stderr, content: fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '' });
    }

    // Số đo người học ghi vào các bảng trong bài giảng -> <bài>/labs/my-notes.json
    if (url.pathname === '/api/notes') {
      const lecture = req.method === 'GET' ? q.get('lecture') : null;
      const b = req.method === 'PUT' ? await readBody(req, 256 * 1024) : null;
      const name = lecture || (b && b.lecture);
      if (typeof name !== 'string' || !/^\d-\d-[a-z0-9-]+$/.test(name) || !fs.existsSync(path.join(root, name))) {
        return json(res, 400, { error: 'bài không hợp lệ' });
      }
      const dir = path.join(root, name, 'labs');
      const file = path.join(dir, 'my-notes.json');
      if (req.method === 'GET') {
        let notes = {};
        try { notes = JSON.parse(fs.readFileSync(file, 'utf8')); } catch (e) { notes = {}; }
        return json(res, 200, { notes });
      }
      if (req.method === 'PUT') {
        const notes = b.notes;
        const okShape = notes && typeof notes === 'object' && !Array.isArray(notes) &&
          Object.entries(notes).every(([k, v]) => k.length < 400 && v && typeof v.v === 'string' && v.v.length < 500 && typeof v.t === 'number');
        if (!okShape) return json(res, 400, { error: 'dữ liệu ghi chép không hợp lệ' });
        fs.mkdirSync(dir, { recursive: true });
        fs.writeFileSync(file, JSON.stringify(notes, null, 2));
        return json(res, 200, { ok: true });
      }
    }

    if (url.pathname === '/api/stop' && req.method === 'POST') {
      if (current) spawnSync('taskkill', ['/pid', String(current.child.pid), '/T', '/F']);
      return json(res, 200, { ok: true });
    }

    if (url.pathname === '/api/run' && req.method === 'POST') {
      const b = await readBody(req);
      const labRoot = lectureRoot(b.lecture);
      const src = b.src === 'solutions' ? 'solutions' : 'exercises';
      const flags = typeof b.flags === 'string' ? b.flags.trim() : '';
      const flagErr = flags && badFlags(flags);
      if (flagErr) return json(res, 400, { error: flagErr });
      const steps = labRoot && plan(b.lecture, labRoot, b.target, src, flags);
      if (!steps) return json(res, 400, { error: 'mục chạy không hợp lệ' });
      if (current) return json(res, 409, { error: 'đang có một lần chạy khác (GPU chỉ chạy một việc một lúc)' });
      res.on('close', () => { if (current) spawnSync('taskkill', ['/pid', String(current.child.pid), '/T', '/F']); });
      return runSteps(res, steps);
    }
    return json(res, 404, { error: 'không có API này' });
  } catch (e) {
    return json(res, e instanceof HttpError ? e.code : 500, { error: String(e.message || e) });
  }
}

// ---------------------------------------------------------------- server
http
  .createServer((request, response) => {
    const url = new URL(request.url || '/', `http://${request.headers.host || '127.0.0.1'}`);
    if (url.pathname.startsWith('/api/')) return void api(request, response, url);

    let pathname = decodeURIComponent(url.pathname);
    if (pathname === '/') pathname = '/index.html';
    if (pathname.endsWith('/')) pathname += 'index.html';
    const file = path.resolve(root, '.' + pathname);

    if (!file.startsWith(root + path.sep)) {
      response.writeHead(403);
      response.end('Forbidden');
      return;
    }

    fs.readFile(file, (error, data) => {
      if (error) {
        response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        response.end('Không tìm thấy: ' + pathname);
        return;
      }
      response.writeHead(200, {
        'Content-Type': types[path.extname(file).toLowerCase()] || 'application/octet-stream',
        'Cache-Control': 'no-store'
      });
      response.end(data);
    });
  })
  .listen(port, '127.0.0.1', () => {
    console.log(`Đang phục vụ: http://127.0.0.1:${port}/`);
    console.log(`Studio:      http://127.0.0.1:${port}/studio/`);
    console.log(`Lab runner:  mở một bài giảng, bấm "▶ Làm ngay" cạnh file bài tập (hoặc /runner/)`);
    console.log(`Shell: ${PWSH} · Python: ${PYTHON.join(' ')}`);
  });
