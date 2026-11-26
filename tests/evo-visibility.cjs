// 자가진화 시각 입력 가시성 검증 (분석 전용 · AI 학습에는 사용 안 함)
//  실제 렌더 버퍼(광각 64×64 · 망원 32×32)에서 축소 입력을 만들고, 선형(리지) 모델이 정답을 얼마나 복원하는지 잰다
//  ① 차선: 8×8 흑백 / 16×16 RGB / LiDAR → 차선(안쪽·바깥) 분류 정확도, 횡오차 R²·MAE
//  ② 신호: 6×6 RGB / 12×12 RGB 크롭 → 적·황·녹 분류 정확도 (정지선 거리 구간별)
//  밝기·대비 ±20% + 픽셀 노이즈(σ 0.02)를 적용 (2단계 학습과 같은 시각 무작위화)
// 사용: PORT=5175 node tests/evo-visibility.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage(); await p.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch {} });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  if (process.env.SKIPLANE) await p.addInitScript(() => { window.__SKIPLANE = 1; });
  await p.goto(`http://localhost:${process.env.PORT || 5175}/`); await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  const r = await p.evaluate(async () => {
    lab.paused = true;
    const { World } = await import('/src/world/world.js'), S = await import('/src/ai/scenarios.js'), { SensorSuite } = await import('/src/sensors/sensorSuite.js');
    const { RNG } = await import('/src/util/math.js');
    const view = lab.view, R0 = 4, C0 = 10;
    // ---- 특징 추출 ----
    const gray8 = (im) => { const o = []; for (let by = 0; by < 8; by++) for (let bx = 0; bx < 8; bx++) { let s = 0; for (let y = by * 8; y < by * 8 + 8; y++) for (let x = bx * 8; x < bx * 8 + 8; x++) { const q = (y * 64 + x) * 3; s += 0.299 * im[q] + 0.587 * im[q + 1] + 0.114 * im[q + 2]; } o.push(s / 64 / 255); } return o; };
    const rgb16 = (im) => { const o = []; for (let by = 0; by < 16; by++) for (let bx = 0; bx < 16; bx++) for (let c = 0; c < 3; c++) { let s = 0; for (let y = by * 4; y < by * 4 + 4; y++) for (let x = bx * 4; x < bx * 4 + 4; x++) s += im[(y * 64 + x) * 3 + c]; o.push(s / 16 / 255); } return o; };
    const pool = (im, r0, c0, h, w, mode) => { const o = [], base = 64 * 64 * 3, bh = h / 6, bw = w / 6; for (let by = 0; by < 6; by++) for (let bx = 0; bx < 6; bx++) for (let c = 0; c < 3; c++) { let s = 0, m = 0; for (let y = Math.floor(by * bh); y < Math.floor((by + 1) * bh); y++) for (let x = Math.floor(bx * bw); x < Math.floor((bx + 1) * bw); x++) { const v = im[base + ((r0 + y) * 32 + c0 + x) * 3 + c]; s += v; if (v > m) m = v; } const cnt = (Math.floor((by + 1) * bh) - Math.floor(by * bh)) * (Math.floor((bx + 1) * bw) - Math.floor(bx * bw)); o.push(mode === 'max' ? m / 255 : s / cnt / 255); } return o; };
    const tele = (im, n) => { const k = 12 / n, o = [], base = 64 * 64 * 3; for (let by = 0; by < n; by++) for (let bx = 0; bx < n; bx++) for (let c = 0; c < 3; c++) { let s = 0; for (let y = 0; y < k; y++) for (let x = 0; x < k; x++) s += im[base + ((R0 + by * k + y) * 32 + C0 + bx * k + x) * 3 + c]; o.push(s / (k * k) / 255); } return o; };
    // 시각 무작위화 (학습과 동일 범위)
    const vis = (im, rr) => { const bb = 1 + rr.range(-0.2, 0.2), cc = 1 + rr.range(-0.2, 0.2); for (let i = 0; i < im.length; i++) { const v = ((im[i] - 128) * cc + 128) * bb + rr.gauss() * 0.02 * 255; im[i] = v < 0 ? 0 : v > 255 ? 255 : v; } return im; };
    // ---- 리지 회귀 (정규방정식) ----
    const fit = (X, y, lam) => { const d = X[0].length + 1, A = Array.from({ length: d }, () => new Float64Array(d)), bv = new Float64Array(d); for (let n = 0; n < X.length; n++) { const x = [1, ...X[n]]; for (let i = 0; i < d; i++) { bv[i] += x[i] * y[n]; for (let j = i; j < d; j++) A[i][j] += x[i] * x[j]; } } for (let i = 0; i < d; i++) { for (let j = 0; j < i; j++) A[i][j] = A[j][i]; A[i][i] += lam * X.length; } for (let i = 0; i < d; i++) { let pv = i; for (let q = i + 1; q < d; q++) if (Math.abs(A[q][i]) > Math.abs(A[pv][i])) pv = q; [A[i], A[pv]] = [A[pv], A[i]]; [bv[i], bv[pv]] = [bv[pv], bv[i]]; for (let q = 0; q < d; q++) { if (q === i) continue; const f = A[q][i] / A[i][i]; if (!f) continue; for (let c = i; c < d; c++) A[q][c] -= f * A[i][c]; bv[q] -= f * bv[i]; } } return Array.from(bv, (v, i) => v / A[i][i]); };
    const pred = (w, x) => w[0] + x.reduce((s, v, i) => s + v * w[i + 1], 0);
    const out = {};
    // ================= ① 차선 =================
    const L = [];
    const rr = new RNG(7);
    for (let k = 0; k < (window.__SKIPLANE ? 0 : 900); k++) {
      const w = new World(50000 + k, { npcCount: 0, pedCount: 0, hazards: false }), net = w.network, ego = w.ego;
      let ok = false;
      for (let t = 0; t < 30 && !ok; t++) {
        const pathId = rr.int(2), path = net.paths[pathId], dir = rr.chance(0.5) ? 1 : -1, lane = rr.int(2), s0 = rr.range(0, path.length);
        const pt = path.pointAt(s0, net.laneOffset(dir, lane));
        if (net.nearIntersection(pt.x, pt.z, 30)) continue;
        S.placeCar(w, ego, { pathId, dir, lane, s: s0, lat: rr.range(-0.6, 0.6), headingErr: rr.range(-4, 4) * Math.PI / 180, speed: 10 });
        ok = true;
      }
      if (!ok) continue;
      view.sync(w);
      const im = vis(view.renderSensorCamera(ego, null, true).slice(0, 64 * 64 * 3), rr);
      const ss = new SensorSuite(); ss.reset(); ss.lidarNoise = 0.005;
      const lid = Array.from(ss.lidar(w, ego).ranges, (v) => v / 40);
      L.push({ g8: gray8(im), c16: rgb16(im), lid, lane: S.laneIndexNearest(w, ego), e: S.laneErrorNearest(w, ego) });
    }
    const split = Math.floor(L.length * 0.7);
    const evalLane = (key, lam) => {
      const X = L.map((s) => s[key]), tr = X.slice(0, split), te = X.slice(split);
      const wl = fit(tr, L.slice(0, split).map((s) => s.lane), lam), we = fit(tr, L.slice(0, split).map((s) => s.e), lam);
      let acc = 0, se = 0, st = 0, ae = 0; const ys = L.slice(split).map((s) => s.e), my = ys.reduce((a, b2) => a + b2, 0) / ys.length;
      te.forEach((x, i) => { const s = L[split + i]; if ((pred(wl, x) > 0.5 ? 1 : 0) === s.lane) acc++; const pe = pred(we, x); se += (pe - s.e) ** 2; st += (s.e - my) ** 2; ae += Math.abs(pe - s.e); });
      return { dims: X[0].length, laneAcc: +(acc / te.length * 100).toFixed(1), offsetR2: +(1 - se / st).toFixed(3), offsetMAEcm: +(ae / te.length * 100).toFixed(1) };
    };
    if (!window.__SKIPLANE) out.lane = { samples: L.length, test: L.length - split, gray8: evalLane('g8', 1e-3), rgb16: evalLane('c16', 1e-2), lidar: evalLane('lid', 1e-4), offsetStdCm: +(Math.sqrt(L.reduce((a, s) => a + s.e * s.e, 0) / L.length) * 100).toFixed(1) };
    // ================= ② 신호 =================
    const T = [];
    const rr2 = new RNG(11);
    const states = ['red', 'yellow', 'green'];
    for (let k = 0; k < 700; k++) {
      const w = new World(60000 + k, { npcCount: 0, pedCount: 0, hazards: false }), net = w.network, ego = w.ego;
      const pathId = rr2.int(2), path = net.paths[pathId], dir = rr2.chance(0.5) ? 1 : -1;
      const it = path.intersections[rr2.int(path.intersections.length)], stopS = net.stopLineS(path, it.s, dir), D = rr2.range(5, 60);
      const lane = rr2.int(2);
      S.placeCar(w, ego, { pathId, dir, lane, s: path.wrapS(stopS - dir * (D + ego.hl)), lat: rr2.range(-0.3, 0.3), headingErr: rr2.range(-3, 3) * Math.PI / 180, speed: 8 });
      const si = rr2.int(3), L0 = w.lights.L;
      const local = si === 2 ? rr2.range(0.5, L0.green - 0.5) : si === 1 ? L0.green + rr2.range(0.2, L0.yellow - 0.2) : L0.green + L0.yellow + rr2.range(0.5, 8);
      w.lights.setLocal(it.inter.id, pathId, local);
      const st = w.lights.state(it.inter.id, pathId);
      view.sync(w);
      const im = vis(view.renderSensorCamera(ego, null, false).slice(), rr2);
      T.push({ t6: tele(im, 6), t12: tele(im, 12), a: pool(im, 0, 8, 18, 24, 'avg'), m: pool(im, 0, 8, 18, 24, 'max'), mc: pool(im, 4, 10, 12, 12, 'max'), mf: pool(im, 0, 0, 18, 32, 'max'), s: states.indexOf(st), D });
    }
    const sp2 = Math.floor(T.length * 0.7);
    const evalLight = (key, lam) => {
      const X = T.map((s) => s[key]), W = [0, 1, 2].map((c) => fit(X.slice(0, sp2), T.slice(0, sp2).map((s) => (s.s === c ? 1 : 0)), lam));
      const bins = { '5~20m': [0, 0], '20~40m': [0, 0], '40~60m': [0, 0] }, conf = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      X.slice(sp2).forEach((x, i) => { const s = T[sp2 + i], sc = W.map((w) => pred(w, x)), c = sc.indexOf(Math.max(...sc)); const bk = s.D < 20 ? '5~20m' : s.D < 40 ? '20~40m' : '40~60m'; bins[bk][1]++; if (c === s.s) bins[bk][0]++; conf[s.s][c]++; });
      const tot = Object.values(bins).reduce((a, v) => [a[0] + v[0], a[1] + v[1]], [0, 0]);
      return { dims: X[0].length, acc: +(tot[0] / tot[1] * 100).toFixed(1), byDist: Object.fromEntries(Object.entries(bins).map(([k2, v]) => [k2, `${(v[0] / Math.max(1, v[1]) * 100).toFixed(0)}% (${v[1]})`])), confusion_rowTrue_RYG: conf };
    };
    out.light = { samples: T.length, test: T.length - sp2, chance: '33%', '현재 창 12×12→6×6 평균': evalLight('t6', 1e-3), '현재 창 12×12 원본': evalLight('t12', 1e-2), '현재 창 12×12→6×6 최댓값': evalLight('mc', 1e-3), '넓은 창 18×24→6×6 평균': evalLight('a', 1e-3), '넓은 창 18×24→6×6 최댓값': evalLight('m', 1e-3), '상단 전체 18×32→6×6 최댓값': evalLight('mf', 1e-3) };
    for (const k of Object.keys(out.light)) if (out.light[k] && out.light[k].confusion_rowTrue_RYG) delete out.light[k].confusion_rowTrue_RYG;
    return out;
  });
  console.log(JSON.stringify(r, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
