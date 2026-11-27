// 도로망: 두 개의 닫힌 루프(A: 가로형, B: 세로형)가 교차하여 4개의 신호 교차로를 만든다.
// 모든 차량 경로는 "경로(path) + 방향(dir) + 차선(lane)"으로 표현된다.
// 좌표계: 월드 (x, z) 평면. heading θ → 전방 (cosθ, sinθ), 우측 (-sinθ, cosθ)
// 차선 오프셋은 경로 우측 법선 n = (-tz, tx) 방향으로 측정. 우측 통행.
import { CONFIG } from '../config.js';
import { RNG } from '../util/math.js';

const R = CONFIG.road;

export class Path {
  constructor(id, xs, zs) {
    this.id = id;
    const n = xs.length;
    this.n = n;
    this.x = Float64Array.from(xs);
    this.z = Float64Array.from(zs);
    this.tx = new Float64Array(n);
    this.tz = new Float64Array(n);
    this.kappa = new Float64Array(n);
    this.s = new Float64Array(n);
    let L = 0;
    for (let i = 0; i < n; i++) {
      this.s[i] = L;
      const j = (i + 1) % n;
      L += Math.hypot(this.x[j] - this.x[i], this.z[j] - this.z[i]);
    }
    this.length = L;
    this.spacing = L / n;
    for (let i = 0; i < n; i++) {
      const a = (i - 1 + n) % n, b = (i + 1) % n;
      let dx = this.x[b] - this.x[a], dz = this.z[b] - this.z[a];
      const l = Math.hypot(dx, dz) || 1;
      this.tx[i] = dx / l; this.tz[i] = dz / l;
    }
    for (let i = 0; i < n; i++) {
      const a = (i - 1 + n) % n, b = (i + 1) % n;
      const ha = Math.atan2(this.tz[a], this.tx[a]);
      const hb = Math.atan2(this.tz[b], this.tx[b]);
      let dh = hb - ha;
      while (dh > Math.PI) dh -= 2 * Math.PI;
      while (dh < -Math.PI) dh += 2 * Math.PI;
      this.kappa[i] = dh / (2 * this.spacing); // 양수 = 우회전 방향 곡률(+s 기준)
    }
    this.intersections = []; // {s, inter}
    this.crosswalks = [];    // {s, cw}
  }

  wrapS(s) { const L = this.length; s %= L; return s < 0 ? s + L : s; }
  // dir 방향으로 a에서 b까지의 부호 있는 거리 ([-L/2, L/2])
  ds(a, b, dir = 1) {
    let d = (b - a) * dir;
    const L = this.length;
    d %= L; if (d > L / 2) d -= L; if (d < -L / 2) d += L;
    return d;
  }
  idxOf(s) { return Math.floor(this.wrapS(s) / this.spacing) % this.n; }

  // 호 길이 s에서 위치/접선 (선형 보간)
  pointAt(s, off = 0) {
    s = this.wrapS(s);
    const f = s / this.spacing;
    const i = Math.floor(f) % this.n, j = (i + 1) % this.n, t = f - Math.floor(f);
    const tx = this.tx[i] * (1 - t) + this.tx[j] * t;
    const tz = this.tz[i] * (1 - t) + this.tz[j] * t;
    const l = Math.hypot(tx, tz) || 1;
    const ux = tx / l, uz = tz / l;
    const x = this.x[i] * (1 - t) + this.x[j] * t - uz * off;
    const z = this.z[i] * (1 - t) + this.z[j] * t + ux * off;
    return { x, z, tx: ux, tz: uz, heading: Math.atan2(uz, ux) };
  }
  curvatureAt(s) { return this.kappa[this.idxOf(s)]; }

  // 위치를 경로에 투영 → { s, d(우측 법선 방향 횡거리), idx, heading }
  project(x, z, hint = -1, window = 40, allowGlobal = true) {
    let best = -1, bd = Infinity;
    if (hint >= 0) {
      for (let k = -window; k <= window; k++) {
        const i = (hint + k + this.n) % this.n;
        const dx = x - this.x[i], dz = z - this.z[i];
        const d = dx * dx + dz * dz;
        if (d < bd) { bd = d; best = i; }
      }
    }
    if (hint < 0 || (allowGlobal && bd > 400)) {
      for (let i = 0; i < this.n; i++) {
        const dx = x - this.x[i], dz = z - this.z[i];
        const d = dx * dx + dz * dz;
        if (d < bd) { bd = d; best = i; }
      }
    }
    const i = best;
    const dx = x - this.x[i], dz = z - this.z[i];
    const along = dx * this.tx[i] + dz * this.tz[i];
    const d = -dx * this.tz[i] + dz * this.tx[i];
    const s = this.wrapS(this.s[i] + along);
    return { s, d, idx: i, heading: Math.atan2(this.tz[i], this.tx[i]) };
  }
}

// 둥근 사각형 + 부드러운 S/범프 커브를 촘촘히 생성 후 균일 재샘플링
function buildLoop(id, W, H, r, wiggles) {
  const fx = [], fz = [];
  const step = 0.2;
  const push = (x, z) => { fx.push(x); fz.push(z); };
  const line = (x0, z0, x1, z1) => {
    const L = Math.hypot(x1 - x0, z1 - z0), n = Math.max(1, Math.round(L / step));
    for (let i = 0; i < n; i++) push(x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n);
  };
  const arc = (cx, cz, a0, a1) => {
    const n = Math.max(2, Math.round(Math.abs(a1 - a0) * r / step));
    for (let i = 0; i < n; i++) { const a = a0 + (a1 - a0) * i / n; push(cx + r * Math.cos(a), cz + r * Math.sin(a)); }
  };
  const a = W - r, b = H - r;
  line(-a, -H, a, -H);                         // 위쪽 변 (+x 방향)
  arc(a, -b, -Math.PI / 2, 0);                 // 우상단 코너
  line(W, -b, W, b);                           // 오른쪽 변
  arc(a, b, 0, Math.PI / 2);                   // 우하단
  line(a, H, -a, H);                           // 아래쪽 변 (-x 방향)
  arc(-a, b, Math.PI / 2, Math.PI);            // 좌하단
  line(-W, b, -W, -b);                         // 왼쪽 변
  arc(-a, -b, Math.PI, 1.5 * Math.PI);         // 좌상단

  // 직선 구간의 부드러운 범프 커브 (반 사인파: 양 끝 곡률 0 → 연속)
  for (let i = 0; i < fx.length; i++) {
    for (const w of wiggles) {
      if (Math.abs(fz[i] - w.z) < 1e-6 && fx[i] > w.x0 && fx[i] < w.x1) {
        fz[i] += w.amp * Math.sin(Math.PI * (fx[i] - w.x0) / (w.x1 - w.x0));
      }
    }
  }
  // 균일 재샘플링
  const cum = [0];
  for (let i = 1; i <= fx.length; i++) {
    const j = i % fx.length;
    cum.push(cum[i - 1] + Math.hypot(fx[j] - fx[i - 1], fz[j] - fz[i - 1]));
  }
  const L = cum[cum.length - 1];
  const N = Math.round(L / R.sampleSpacing);
  const xs = [], zs = [];
  let k = 0;
  for (let i = 0; i < N; i++) {
    const s = (i * L) / N;
    while (cum[k + 1] < s) k++;
    const t = (s - cum[k]) / (cum[k + 1] - cum[k] || 1);
    const j = (k + 1) % fx.length;
    xs.push(fx[k] + (fx[j] - fx[k]) * t);
    zs.push(fz[k] + (fz[j] - fz[k]) * t);
  }
  return new Path(id, xs, zs);
}

export class RoadNetwork {
  // opts: { loopA, loopB, wiggle } — 생략하면 기본 도시(CONFIG.road). 변형 도시(미학습 도로 평가)는 scenarios.cityVariant(seed)
  constructor(opts = {}) {
    const A = opts.loopA || R.loopA, B = opts.loopB || R.loopB, amp = opts.wiggle ?? R.wiggleAmplitude;
    // S자 범프 구간: 교차로(x = ±B.halfW) 22m 뒤 ~ 코너 시작 2m 전 (기본 도시: 72 ~ 118m)
    const wx0 = B.halfW + 22, wx1 = A.halfW - A.radius - 2;
    this.variant = opts.variant ?? null;
    this.paths = [
      buildLoop(0, A.halfW, A.halfH, A.radius, wx1 - wx0 > 20 ? [
        { z: -A.halfH, x0: wx0, x1: wx1, amp: -amp },
        { z: A.halfH, x0: -wx1, x1: -wx0, amp: amp },
      ] : []),
      buildLoop(1, B.halfW, B.halfH, B.radius, []),
    ];
    this.paths[0].name = 'A'; this.paths[1].name = 'B';
    this.halfRoad = R.halfRoad;
    this.edge = R.halfRoad + R.shoulder;           // 도로 가장자리(연석)
    this.boxHalf = this.edge + 0.4;                // 교차로 박스 반폭
    this.intersections = [];
    this.crosswalks = [];
    this._findIntersections();
    this._buildCrosswalks();
    this._buildCurbs();
    this._buildBuildings();
    this._buildConnectors();
  }

  // 경로 id → Path(루프) 또는 Connector(교차로 회전 경로). 루프 id 0,1 / 회전 경로 id 2+
  path(id) { return id < this.paths.length ? this.paths[id] : this.connectors[id - this.paths.length]; }
  isConnector(id) { return id >= this.paths.length; }

  // 교차로마다 (진입 경로 × 방향 × 좌/우회전) 회전 경로 생성
  _buildConnectors() {
    this.connectors = [];
    this._connIndex = new Map();
    const nL = R.lanesPerDirection;
    for (const inter of this.intersections) {
      for (let p = 0; p < 2; p++) {
        for (const dir of [-1, 1]) {
          for (const turn of ['left', 'right']) {
            const c = new Connector(this, this.paths.length + this.connectors.length, inter, p, dir, turn,
              turn === 'right' ? nL - 1 : 0, turn === 'right' ? nL - 1 : 0);
            this._connIndex.set(`${inter.id}:${p}:${dir}:${turn}`, c);
            this.connectors.push(c);
          }
        }
      }
    }
  }
  findConnector(interId, pathId, dir, turn) { return this._connIndex.get(`${interId}:${pathId}:${dir}:${turn}`) || null; }

  // (x,z)가 어느 도로든 포장면 위에 있는지 (회전 중 차량의 도로 이탈 판정)
  onPavement(x, z, inter, margin = 0) {
    for (const path of this.paths) {
      const pr = path.project(x, z, path.idxOf(inter.s[path.id]), 40, false);
      if (Math.abs(pr.d) < this.edge - margin) return true;
    }
    return false;
  }

  laneOffset(dir, lane) { return dir * (lane + 0.5) * R.laneWidth; }

  _findIntersections() {
    const [P, Q] = this.paths;
    for (let i = 0; i < P.n; i++) {
      const i2 = (i + 1) % P.n;
      for (let j = 0; j < Q.n; j++) {
        const j2 = (j + 1) % Q.n;
        // 선분 교차
        const ax = P.x[i], az = P.z[i], bx = P.x[i2], bz = P.z[i2];
        const cx = Q.x[j], cz = Q.z[j], dx = Q.x[j2], dz = Q.z[j2];
        const den = (bx - ax) * (dz - cz) - (bz - az) * (dx - cx);
        if (Math.abs(den) < 1e-9) continue;
        const t = ((cx - ax) * (dz - cz) - (cz - az) * (dx - cx)) / den;
        const u = ((cx - ax) * (bz - az) - (cz - az) * (bx - ax)) / den;
        if (t >= 0 && t < 1 && u >= 0 && u < 1) {
          const inter = {
            id: this.intersections.length,
            x: ax + (bx - ax) * t, z: az + (bz - az) * t,
            s: [P.s[i] + t * P.spacing, Q.s[j] + u * Q.spacing],
          };
          this.intersections.push(inter);
          P.intersections.push({ s: inter.s[0], inter });
          Q.intersections.push({ s: inter.s[1], inter });
        }
      }
    }
  }

  _buildCrosswalks() {
    // 교차로 각 진입부(경로당 양쪽)에 횡단보도, 정지선은 그 바깥쪽
    for (const inter of this.intersections) {
      for (let p = 0; p < 2; p++) {
        for (const side of [-1, 1]) {
          const s = this.paths[p].wrapS(inter.s[p] + side * (this.boxHalf + 2.0));
          this._addCrosswalk(p, s, inter);
        }
      }
    }
    // 신호 없는 중간 횡단보도 (보행자 우선)
    const mids = [[0, 150, 0], [0, -150, 0], [1, 50, 0], [1, -50, 0]];
    for (const [p, x, z] of mids) {
      const pr = this.paths[p].project(x, z);
      this._addCrosswalk(p, pr.s, null);
    }
  }
  _addCrosswalk(p, s, inter) {
    const path = this.paths[p];
    const pt = path.pointAt(s);
    const cw = { id: this.crosswalks.length, path: p, s, inter, x: pt.x, z: pt.z, tx: pt.tx, tz: pt.tz, width: 3.0 };
    this.crosswalks.push(cw);
    path.crosswalks.push({ s, cw });
  }

  // 정지선 위치: 교차로 s에서 진입 방향 바깥쪽
  stopLineS(path, interS, dir) { return path.wrapS(interS - dir * (this.boxHalf + 4.2)); }

  // 다른 도로의 포장 영역 안인지 (교차로 판정용)
  insideOtherRoad(pathId, x, z, margin = 0) {
    for (const inter of this.intersections) {
      const dx = x - inter.x, dz = z - inter.z;
      if (dx * dx + dz * dz > 900) continue;
      const other = this.paths[1 - pathId];
      const pr = other.project(x, z, other.idxOf(inter.s[1 - pathId]), 30);
      if (Math.abs(pr.d) < this.edge + margin) return true;
    }
    return false;
  }
  nearIntersection(x, z, r = 12) {
    for (const inter of this.intersections) {
      const dx = x - inter.x, dz = z - inter.z;
      if (dx * dx + dz * dz < r * r) return inter;
    }
    return null;
  }

  _buildCurbs() {
    // 연석 선분 (LiDAR가 감지하는 물리적 구조물). 교차로 개구부는 제외
    this.curbSegments = [];
    for (const path of this.paths) {
      for (const side of [-1, 1]) {
        let prev = null;
        for (let i = 0; i <= path.n; i++) {
          const pt = path.pointAt(i * path.spacing, side * this.edge);
          const open = this.insideOtherRoad(path.id, pt.x, pt.z, 0.5);
          if (prev && !open) this.curbSegments.push([prev.x, prev.z, pt.x, pt.z]);
          prev = open ? null : pt;
        }
      }
    }
    // 그리드 인덱스 (10m 셀)
    this.grid = new Map();
    const key = (cx, cz) => cx * 100000 + cz;
    this._gridKey = key;
    const addSeg = (seg) => {
      const minx = Math.floor(Math.min(seg[0], seg[2]) / 10), maxx = Math.floor(Math.max(seg[0], seg[2]) / 10);
      const minz = Math.floor(Math.min(seg[1], seg[3]) / 10), maxz = Math.floor(Math.max(seg[1], seg[3]) / 10);
      for (let cx = minx; cx <= maxx; cx++) for (let cz = minz; cz <= maxz; cz++) {
        const k = key(cx, cz);
        if (!this.grid.has(k)) this.grid.set(k, []);
        this.grid.get(k).push(seg);
      }
    };
    this._addSeg = addSeg;
    for (const s of this.curbSegments) addSeg(s);
  }

  _buildBuildings() {
    // 도로/보도와 겹치지 않는 위치에 단순 건물 박스 배치 (시드 고정)
    const rng = new RNG(777);
    this.buildings = [];
    const clear = this.edge + R.sidewalkWidth + 2;
    for (let gx = -200; gx <= 200; gx += 16) {
      for (let gz = -170; gz <= 170; gz += 16) {
        if (!rng.chance(0.55)) continue;
        const w = rng.range(6, 12), d = rng.range(6, 12), h = rng.range(5, 22);
        const x = gx + rng.range(-3, 3), z = gz + rng.range(-3, 3);
        const rad = Math.hypot(w, d) / 2;
        let ok = true;
        for (const p of this.paths) {
          const pr = p.project(x, z);
          if (Math.abs(pr.d) < clear + rad) { ok = false; break; }
        }
        if (!ok) continue;
        const b = { x, z, w, d, h };
        this.buildings.push(b);
        const hx = w / 2, hz = d / 2;
        const c = [[x - hx, z - hz], [x + hx, z - hz], [x + hx, z + hz], [x - hx, z + hz]];
        for (let i = 0; i < 4; i++) this._addSeg([c[i][0], c[i][1], c[(i + 1) % 4][0], c[(i + 1) % 4][1]]);
      }
    }
  }

  // 반경 내 정적 구조물 선분 (연석 + 건물)
  staticSegmentsNear(x, z, r) {
    const out = new Set();
    const minx = Math.floor((x - r) / 10), maxx = Math.floor((x + r) / 10);
    const minz = Math.floor((z - r) / 10), maxz = Math.floor((z + r) / 10);
    for (let cx = minx; cx <= maxx; cx++) for (let cz = minz; cz <= maxz; cz++) {
      const arr = this.grid.get(this._gridKey(cx, cz));
      if (arr) for (const s of arr) out.add(s);
    }
    return out;
  }
}

// ----------------------------------------------------------------------------
// 교차로 회전 경로 (Connector)
//  진입 차선 → 3차 베지어 곡선(원호 근사) → 교차 루프의 진출 차선(lead-out 40m)으로 이어지는 열린 경로.
//  Path와 같은 인터페이스(pointAt/project/ds/curvatureAt)를 제공해 전문가·NPC·센서 코드가 그대로 사용.
//  회전 중 차량은 route = { path: connector.id, dir: 1, lane: 0 }, refOffset = 0 (회전 경로 자체가 차선 중심).
// ----------------------------------------------------------------------------
export class Connector {
  constructor(net, id, inter, p, dir, turn, laneIn, laneOut) {
    const T = CONFIG.turns;
    this.id = id; this.isConnector = true; this.turn = turn; this.inter = inter.id;
    const P = net.paths[p], Q = net.paths[1 - p];
    const offIn = net.laneOffset(dir, laneIn);
    const e = P.pointAt(inter.s[p], offIn);
    const ux = e.tx * dir, uz = e.tz * dir;                    // 진입 진행 방향
    const want = turn === 'right' ? [-uz, ux] : [uz, -ux];     // 우회전 = 진행 방향의 오른쪽
    const qt = Q.pointAt(inter.s[1 - p]);
    const dirX = qt.tx * want[0] + qt.tz * want[1] > 0 ? 1 : -1;
    const offOut = net.laneOffset(dirX, laneOut);
    const xq = Q.pointAt(inter.s[1 - p], offOut);
    const wx = xq.tx * dirX, wz = xq.tz * dirX;               // 진출 진행 방향
    // 두 차선 중심선의 교점 P1
    const den = ux * wz - uz * wx;
    const t = ((xq.x - e.x) * wz - (xq.z - e.z) * wx) / den;
    const p1x = e.x + ux * t, p1z = e.z + uz * t;
    const phi = Math.acos(Math.max(-1, Math.min(1, ux * wx + uz * wz)));
    const Rr = turn === 'right' ? T.rightRadius : T.leftRadius;
    const tl = Rr * Math.tan(phi / 2), k = (4 / 3) * Math.tan(phi / 4) * Rr;
    const b = [[p1x - ux * tl, p1z - uz * tl], [0, 0], [0, 0], [p1x + wx * tl, p1z + wz * tl]];
    b[1] = [b[0][0] + ux * k, b[0][1] + uz * k];
    b[2] = [b[3][0] - wx * k, b[3][1] - wz * k];
    // 베지어 촘촘히 샘플링 → 0.5m 간격 재샘플 → 진출 차선 lead-out 추가
    const fine = [];
    for (let i = 0; i <= 400; i++) {
      const u = i / 400, a = 1 - u;
      fine.push([a * a * a * b[0][0] + 3 * a * a * u * b[1][0] + 3 * a * u * u * b[2][0] + u * u * u * b[3][0],
        a * a * a * b[0][1] + 3 * a * a * u * b[1][1] + 3 * a * u * u * b[2][1] + u * u * u * b[3][1]]);
    }
    const xs = [], zs = [];
    const cum = [0];
    for (let i = 1; i < fine.length; i++) cum.push(cum[i - 1] + Math.hypot(fine[i][0] - fine[i - 1][0], fine[i][1] - fine[i - 1][1]));
    const arcLen = cum[cum.length - 1];
    const nArc = Math.max(4, Math.round(arcLen / 0.5));
    let j = 0;
    for (let i = 0; i < nArc; i++) {
      const s = (i * arcLen) / nArc;
      while (cum[j + 1] < s) j++;
      const f = (s - cum[j]) / (cum[j + 1] - cum[j] || 1);
      xs.push(fine[j][0] + (fine[j + 1][0] - fine[j][0]) * f);
      zs.push(fine[j][1] + (fine[j + 1][1] - fine[j][1]) * f);
    }
    const exitS = Q.project(b[3][0], b[3][1]).s;
    for (let i = 0; i <= T.leadOut; i++) {
      const q = Q.pointAt(exitS + dirX * i, offOut);
      xs.push(q.x); zs.push(q.z);
    }
    this.n = xs.length;
    this.x = Float64Array.from(xs); this.z = Float64Array.from(zs);
    this.s = new Float64Array(this.n);
    for (let i = 1; i < this.n; i++) this.s[i] = this.s[i - 1] + Math.hypot(this.x[i] - this.x[i - 1], this.z[i] - this.z[i - 1]);
    this.length = this.s[this.n - 1];
    this.arcLen = this.s[nArc];                 // 이 지점을 지나면 진출 루프 경로로 전환
    this.spacing = 0.5;
    this.tx = new Float64Array(this.n); this.tz = new Float64Array(this.n); this.kappa = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const a = Math.max(0, i - 1), c = Math.min(this.n - 1, i + 1);
      const dx = this.x[c] - this.x[a], dz = this.z[c] - this.z[a], l = Math.hypot(dx, dz) || 1;
      this.tx[i] = dx / l; this.tz[i] = dz / l;
    }
    for (let i = 0; i < this.n; i++) {
      const a = Math.max(0, i - 1), c = Math.min(this.n - 1, i + 1);
      let dh = Math.atan2(this.tz[c], this.tx[c]) - Math.atan2(this.tz[a], this.tx[a]);
      while (dh > Math.PI) dh -= 2 * Math.PI;
      while (dh < -Math.PI) dh += 2 * Math.PI;
      this.kappa[i] = dh / ((this.s[c] - this.s[a]) || 1);
    }
    this.entry = { path: p, dir, lane: laneIn, s: P.project(b[0][0], b[0][1]).s };
    this.exit = { path: 1 - p, dir: dirX, lane: laneOut, s: exitS };
    this.bezier = b;
    this.intersections = []; this.crosswalks = [];
  }
  wrapS(s) { return s; }
  ds(a, b) { return b - a; }
  _idx(s) {
    if (s <= 0) return 0;
    if (s >= this.length) return this.n - 2;
    let lo = 0, hi = this.n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (this.s[m] <= s) lo = m; else hi = m; }
    return lo;
  }
  idxOf(s) { return this._idx(s); }
  pointAt(s, off = 0) {
    let x, z, ux, uz;
    if (s <= 0 || s >= this.length) {           // 양 끝 바깥: 접선 방향 직선 연장
      const i = s <= 0 ? 0 : this.n - 1, e = s <= 0 ? s : s - this.length;
      ux = this.tx[i]; uz = this.tz[i]; x = this.x[i] + ux * e; z = this.z[i] + uz * e;
    } else {
      const i = this._idx(s), t = (s - this.s[i]) / (this.s[i + 1] - this.s[i] || 1);
      x = this.x[i] + (this.x[i + 1] - this.x[i]) * t; z = this.z[i] + (this.z[i + 1] - this.z[i]) * t;
      ux = this.tx[i] * (1 - t) + this.tx[i + 1] * t; uz = this.tz[i] * (1 - t) + this.tz[i + 1] * t;
      const l = Math.hypot(ux, uz) || 1; ux /= l; uz /= l;
    }
    return { x: x - uz * off, z: z + ux * off, tx: ux, tz: uz, heading: Math.atan2(uz, ux) };
  }
  curvatureAt(s) { return s < 0 || s > this.length ? 0 : this.kappa[this._idx(s)]; }
  project(x, z) {
    let best = 0, bd = Infinity;
    for (let i = 0; i < this.n; i++) {
      const dx = x - this.x[i], dz = z - this.z[i], d = dx * dx + dz * dz;
      if (d < bd) { bd = d; best = i; }
    }
    const dx = x - this.x[best], dz = z - this.z[best];
    const along = dx * this.tx[best] + dz * this.tz[best];
    const d = -dx * this.tz[best] + dz * this.tx[best];
    return { s: this.s[best] + along, d, idx: best, heading: Math.atan2(this.tz[best], this.tx[best]) };
  }
}
