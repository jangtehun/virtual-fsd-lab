// ============================================================================
//  V3 관측 생성기: 프레임당 45차원 물리 센서 벡터 × 최근 3프레임 = 135차원
//   [0,12)  거리 LiDAR 12구역 (28빔 270° → 구역별 최솟값 / 40m)
//   [12,28) 노면 반사율 LiDAR 16칸 (근거리 6m: ±3m 10칸 · 원거리 15m: ±3m 6칸, 칸별 평균 반사율)
//   [28,31) 신호 조도 RGB (log 압축)
//   [31,37) Radar 가까운 목표 2개 × (거리/60, 방위/반시야, 상대속도/15)
//   [37,41) 자차: 휠 속도/최고속도, 요레이트(IMU), 직전 조향, 직전 종방향 명령
//   [41,45) 내비: 회전 지시 원-핫(좌·직·우) + 회전까지 거리/100 (GPS 맵매칭, 없으면 1)
//  시뮬레이터 정답값(차선 오차, 신호 상태 등)은 들어가지 않는다 — 모두 물리 센서 모델의 출력.
// ============================================================================
import { CONFIG } from '../config.js';
import { reflectanceAt, lightSensor } from './markings.js';

export const FRAME_N = 45, STACK_N = 3, OBS_N = FRAME_N * STACK_N;
export const OBS_SEG = { lidar: [0, 12], refl: [12, 28], light: [28, 31], radar: [31, 37], ego: [37, 41], nav: [41, 45] };
const NEAR = { dist: 6, n: 10, half: 3 }, FAR = { dist: 15, n: 6, half: 3 }, SUB = 6;   // 칸마다 6점 평균 (빔 발자국)

export class ObservationBuilder {
  constructor(sensors, rng, opts = {}) { this.sensors = sensors; this.rng = rng; this.frames = []; this.hint = {}; this.road = 1; this.reflMode = opts.reflMode || 'normal'; this.trace = opts.trace || false; this.lastTrace = null; this.reflNoise = opts.reflNoise ?? 0.03; }
  reset(opts = {}) { this.frames = []; this.hint = {}; this.road = opts.roadGain ?? 1; this.ambient = opts.ambient ?? 0.05; }

  // 한 프레임 (45). prev = { steer, accel } 직전 명령, nav = Navigator | null, dtS = 결정 간격
  frame(world, ego, nav, prev, dtS, radar = null) {
    const f = new Float32Array(FRAME_N), S = CONFIG.sensors, rng = this.rng;
    // 거리 LiDAR: 28빔을 12구역으로
    const tr = this.trace ? { beams: [], refl: [] } : null;
    const lid = (this.lastLidar = this.sensors.lidar(world, ego, tr)), R = lid.ranges, per = R.length / 12;
    for (let k = 0; k < 12; k++) { let m = Infinity; for (let i = Math.floor(k * per); i < Math.floor((k + 1) * per); i++) m = Math.min(m, R[i]); f[k] = m / S.lidar.maxRange; }
    // 노면 반사율: 차 앞 지점들의 노면 반사율 (차체 좌표 → 월드)
    const c = Math.cos(ego.h), s = Math.sin(ego.h), net = world.network;
    let o = 12;
    for (const row of [NEAR, FAR]) {
      const w = (2 * row.half) / row.n;
      for (let k = 0; k < row.n; k++) {
        let acc = 0;
        for (let j = 0; j < SUB; j++) {
          const lat = -row.half + w * (k + (j + 0.5) / SUB), fwd = row.dist;
          const x = ego.x + c * fwd - s * lat, z = ego.z + s * fwd + c * lat;
          acc += reflectanceAt(net, x, z, this.hint, this.reflMode);
        }
        const nz = rng.gauss() * this.reflNoise;
        f[o++] = Math.min(1, Math.max(0, (acc / SUB) * this.road + nz));
        if (tr) tr.refl.push({ truth: acc / SUB, measured: f[o - 1], noise: nz });
      }
    }
    // 신호 조도
    const L = lightSensor(world, ego, rng, { ambient: this.ambient });
    f[28] = L[0]; f[29] = L[1]; f[30] = L[2];
    // Radar 가까운 목표 2개
    const rad = (this.lastRadar = radar || this.sensors.radar(world, ego, dtS)), half = (S.radar.fovDeg * Math.PI) / 360;
    for (let k = 0; k < 2; k++) {
      const t = rad.targets[k], b = 31 + k * 3;
      if (t) { f[b] = t.dist / S.radar.range; f[b + 1] = t.bearing / half; f[b + 2] = Math.max(-1.5, Math.min(1.5, t.vr / 15)); }
      else { f[b] = 1; f[b + 1] = 0; f[b + 2] = 0; }
    }
    // 자차 (휠 오도메트리 · 자이로 노이즈 포함)
    f[37] = Math.max(0, ego.v + rng.gauss() * 0.05) / CONFIG.vehicle.maxSpeed;
    f[38] = Math.max(-1.5, Math.min(1.5, ego.yawRate + rng.gauss() * 0.01));
    f[39] = prev.steer; f[40] = prev.accel;
    // 내비 (GPS 맵매칭 결과만)
    const tc = nav ? nav.turnCmd : 0;
    f[41] = tc < 0 ? 1 : 0; f[42] = tc === 0 ? 1 : 0; f[43] = tc > 0 ? 1 : 0;
    f[44] = nav && nav.toTurn !== null && nav.toTurn !== undefined && tc !== 0 ? Math.min(1, Math.max(0, nav.toTurn / 100)) : 1;
    if (tr) { tr.frame = f; this.lastTrace = tr; }
    return f;
  }

  // 새 프레임을 맨 앞에 쌓고 135차원 반환 (리셋 직후에는 같은 프레임으로 채움)
  push(f, out = new Float32Array(OBS_N)) {
    if (!this.frames.length) this.frames = [f, f, f];
    else { this.frames.pop(); this.frames.unshift(f); }
    for (let k = 0; k < STACK_N; k++) out.set(this.frames[k], k * FRAME_N);
    return out;
  }
}

// 관측 정규화 (평균·표준편차 고정 적용)
export class ObsNorm {
  constructor(n = OBS_N) { this.n = n; this.mean = new Float32Array(n); this.std = new Float32Array(n).fill(1); this.count = 0; this._m2 = new Float64Array(n); this._mu = new Float64Array(n); }
  update(x) { this.count++; for (let i = 0; i < this.n; i++) { const d = x[i] - this._mu[i]; this._mu[i] += d / this.count; this._m2[i] += d * (x[i] - this._mu[i]); } }
  freeze() { for (let i = 0; i < this.n; i++) { this.mean[i] = this._mu[i]; this.std[i] = Math.max(1e-3, Math.sqrt(this._m2[i] / Math.max(1, this.count - 1))); } }
  apply(x, out = new Float32Array(this.n)) { for (let i = 0; i < this.n; i++) out[i] = Math.max(-5, Math.min(5, (x[i] - this.mean[i]) / this.std[i])); return out; }
  toJSON() { return { mean: Array.from(this.mean), std: Array.from(this.std), count: this.count }; }
  static fromJSON(o) { const z = new ObsNorm(o.mean.length); z.mean = Float32Array.from(o.mean); z.std = Float32Array.from(o.std); z.count = o.count; return z; }
}
