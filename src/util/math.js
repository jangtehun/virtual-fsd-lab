// 수학/난수 유틸리티

export const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
export const lerp = (a, b, t) => a + (b - a) * t;
export const wrapAngle = (a) => {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
};

// 시드 고정 난수 (mulberry32). 상태를 저장/복원할 수 있어 스냅샷 재연에 사용
export class RNG {
  constructor(seed = 1) { this.s = seed >>> 0; }
  next() {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  range(a, b) { return a + (b - a) * this.next(); }
  int(n) { return Math.floor(this.next() * n); }
  pick(arr) { return arr[this.int(arr.length)]; }
  chance(p) { return this.next() < p; }
  gauss() {
    const u = Math.max(1e-9, this.next()), v = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  getState() { return this.s; }
  setState(s) { this.s = s >>> 0; }
}

// 전역 난수 (시뮬레이션 월드 외 용도: 노이즈 등)
export const rng = new RNG(Date.now() & 0xffffffff);

// 2D 레이 vs 선분 교차. 반환: 거리 t (없으면 Infinity)
export function raySegment(ox, oz, dx, dz, ax, az, bx, bz) {
  const ex = bx - ax, ez = bz - az;
  const den = dx * ez - dz * ex;
  if (Math.abs(den) < 1e-9) return Infinity;
  const fx = ax - ox, fz = az - oz;
  const t = (fx * ez - fz * ex) / den;
  const u = (fx * dz - fz * dx) / den;
  if (t >= 0 && u >= 0 && u <= 1) return t;
  return Infinity;
}

// 2D 레이 vs 원
export function rayCircle(ox, oz, dx, dz, cx, cz, r) {
  const fx = ox - cx, fz = oz - cz;
  const b = fx * dx + fz * dz;
  const c = fx * fx + fz * fz - r * r;
  const disc = b * b - c;
  if (disc < 0) return Infinity;
  const s = Math.sqrt(disc);
  const t1 = -b - s;
  if (t1 >= 0) return t1;
  const t2 = -b + s;
  return t2 >= 0 ? 0 : Infinity;
}

// 2D 레이 vs 회전된 박스 (중심 cx,cz, 진행방향 h, 반길이 hl, 반폭 hw)
export function rayOBB(ox, oz, dx, dz, cx, cz, h, hl, hw) {
  const c = Math.cos(h), s = Math.sin(h);
  // 박스 로컬 좌표로 변환 (로컬 x = 전방, 로컬 y = 우측)
  const rx = ox - cx, rz = oz - cz;
  const lox = rx * c + rz * s, loy = -rx * s + rz * c;
  const ldx = dx * c + dz * s, ldy = -dx * s + dz * c;
  let tmin = -Infinity, tmax = Infinity;
  if (Math.abs(ldx) < 1e-9) { if (lox < -hl || lox > hl) return Infinity; }
  else {
    let t1 = (-hl - lox) / ldx, t2 = (hl - lox) / ldx;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
  }
  if (Math.abs(ldy) < 1e-9) { if (loy < -hw || loy > hw) return Infinity; }
  else {
    let t1 = (-hw - loy) / ldy, t2 = (hw - loy) / ldy;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
  }
  if (tmax < tmin || tmax < 0) return Infinity;
  return tmin >= 0 ? tmin : 0;
}

// OBB 꼭짓점 (heading 기준 forward=(cos,sin), right=(-sin,cos))
export function obbCorners(x, z, h, hl, hw) {
  const c = Math.cos(h), s = Math.sin(h);
  const fx = c * hl, fz = s * hl, rx = -s * hw, rz = c * hw;
  return [
    [x + fx + rx, z + fz + rz], [x + fx - rx, z + fz - rz],
    [x - fx - rx, z - fz - rz], [x - fx + rx, z - fz + rz],
  ];
}

// 분리축 정리(SAT)로 두 OBB 충돌 검사
export function obbOverlap(a, b) {
  const ca = obbCorners(a.x, a.z, a.h, a.hl, a.hw);
  const cb = obbCorners(b.x, b.z, b.h, b.hl, b.hw);
  const axes = [a.h, a.h + Math.PI / 2, b.h, b.h + Math.PI / 2];
  for (const ang of axes) {
    const ax = Math.cos(ang), az = Math.sin(ang);
    let amin = Infinity, amax = -Infinity, bmin = Infinity, bmax = -Infinity;
    for (const p of ca) { const d = p[0] * ax + p[1] * az; amin = Math.min(amin, d); amax = Math.max(amax, d); }
    for (const p of cb) { const d = p[0] * ax + p[1] * az; bmin = Math.min(bmin, d); bmax = Math.max(bmax, d); }
    if (amax < bmin || bmax < amin) return false;
  }
  return true;
}

// OBB vs 원
export function obbCircle(a, cx, cz, r) {
  const c = Math.cos(a.h), s = Math.sin(a.h);
  const rx = cx - a.x, rz = cz - a.z;
  const lx = rx * c + rz * s, ly = -rx * s + rz * c;
  const qx = clamp(lx, -a.hl, a.hl), qy = clamp(ly, -a.hw, a.hw);
  const dx = lx - qx, dy = ly - qy;
  return dx * dx + dy * dy < r * r;
}
