// ============================================================================
//  자가진화 AI의 뇌 v2: 순수 Float32Array MLP + 단계별 입력 확장 (가중치 계승)
//
//  전체 입력 270차원 v3 (오직 차량 센서 · 내비 명령, 시뮬레이터 내부 정답값 없음):
//    ranging [0, 48)      LiDAR 28 (최대 거리 정규화) + Radar 5×[존재, 거리, 방위, 상대속도]
//    speed   [48]         휠 속도 / 최고 속도
//    nav     [49]         내비 교차로 회전 명령 (좌 -1, 직진 0, 우 +1)
//    camera  [50, 114)    광각 64×64 RGB → 8×8 블록 평균 휘도(흑백, 0~1)
//    tele    [114, 222)   망원 32×32의 상단 18×32 영역 → 6×6 RGB 블록 최댓값 (작은 신호 불빛 보존)
//    delta   [222, 270)   ranging(t) − ranging(t−1): 끼어들기·급정거·횡방향 쏠림
//  (v2는 카메라 16×16 RGB 768 + 망원 12×12 크롭 432 = 1298차원 → 2단계 파라미터 8.5만 개로 ES가 정체 (iPhone 3,179세대 실측) → v3로 축소)
//  단계마다 쓰는 입력 묶음만 채우고 나머지는 0. 새 묶음의 첫 층 가중치는 0에서 시작 →
//  승격 직후 출력이 이전 단계와 완전히 같다. ES는 '활성' 파라미터만 변이·갱신한다.
//  구조: 270 → Dense(64, tanh) → Dense(32, tanh) → Dense(3, tanh) = [조향, 가속, 제동]
// ============================================================================
import { CONFIG } from '../config.js';
import { IMG_W, IMG_H, WIDE_SIZE, TELE_W, TELE_H, LIDAR_N, RADAR_N, RADAR_F } from '../sensors/sensorSuite.js';

export const EVO_CAM = 8;
export const EVO_CAM_N = EVO_CAM * EVO_CAM;                      // 64 (흑백)
export const EVO_RANGING_N = LIDAR_N + RADAR_N * RADAR_F;        // 48
// 망원 신호 창: 32×32 프레임의 상단 18행 전체 (신호 불빛이 찍히는 범위: 실측 0~16행, 1~31열) → 6×6 RGB 최댓값 풀링
export const TELE_WIN = { r0: 0, c0: 0, h: 18, w: 32 };
export const TELE_OUT = 6, TELE_OUT_N = TELE_OUT * TELE_OUT * 3;  // 108
export const TELE_CROP = TELE_WIN; export const TELE_CROP_N = TELE_OUT_N;   // (이전 이름 호환)

const SEG_SIZES = [['ranging', EVO_RANGING_N], ['speed', 1], ['nav', 1], ['camera', EVO_CAM_N], ['tele', TELE_OUT_N], ['delta', EVO_RANGING_N]];
export const SEG = {};
let _o = 0;
for (const [k, n] of SEG_SIZES) { SEG[k] = [_o, _o + n]; _o += n; }
export const EVO_IN = _o;                                          // 1298
export const EVO_LAYERS = [EVO_IN, 64, 32, 3];
export const EVO_FORMAT = 'vfsd-evo-brain-v3';
export const EVO_FORMAT_V2 = 'vfsd-evo-brain-v2';

export function paramCount(layers = EVO_LAYERS) {
  let n = 0;
  for (let i = 0; i < layers.length - 1; i++) n += layers[i] * layers[i + 1] + layers[i + 1];
  return n;
}
export function inputRanges(inputs) { return inputs.map((k) => SEG[k]).sort((a, b) => a[0] - b[0]); }

// 학습 가능한(=활성) 파라미터 인덱스: 첫 층 중 활성 입력 열 + 이후 모든 층
export function trainableIndices(inputs, layers = EVO_LAYERS) {
  const nin = layers[0], h = layers[1], idx = [];
  const ranges = inputRanges(inputs);
  for (let j = 0; j < h; j++) for (const [a, b] of ranges) for (let i = a; i < b; i++) idx.push(j * nin + i);
  for (let i = nin * h; i < paramCount(layers); i++) idx.push(i);
  return Int32Array.from(idx);
}

// 64×64 RGB(uint8, 행 0 = 위) → 8×8 블록 평균 휘도 (0~1, Rec.601 루마)
export function downsampleCamera(rgb, out, off = 0) {
  const f = IMG_W / EVO_CAM, g = IMG_H / EVO_CAM, k = 1 / (255 * f * g);
  for (let by = 0; by < EVO_CAM; by++) for (let bx = 0; bx < EVO_CAM; bx++) {
    let s = 0;
    for (let y = by * g; y < (by + 1) * g; y++) {
      let p = (y * IMG_W + bx * f) * 3;
      for (let x = 0; x < f; x++, p += 3) s += 0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2];
    }
    out[off + by * EVO_CAM + bx] = s * k;
  }
  return out;
}
// 망원 32×32 RGB(관측 이미지의 WIDE_SIZE 이후)의 신호 창 → 6×6 RGB 블록 최댓값 (0~1): 1~3픽셀짜리 신호 불빛이 평균에 묻히지 않게
export function cropTele(image, out, off) {
  const W = TELE_WIN, bh = W.h / TELE_OUT, bw = W.w / TELE_OUT;
  for (let by = 0; by < TELE_OUT; by++) for (let bx = 0; bx < TELE_OUT; bx++) {
    const y0 = W.r0 + Math.floor(by * bh), y1 = W.r0 + Math.floor((by + 1) * bh), x0 = W.c0 + Math.floor(bx * bw), x1 = W.c0 + Math.floor((bx + 1) * bw);
    let r = 0, g = 0, b = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const p = WIDE_SIZE + (y * TELE_W + x) * 3;
      if (image[p] > r) r = image[p]; if (image[p + 1] > g) g = image[p + 1]; if (image[p + 2] > b) b = image[p + 2];
    }
    const o = off + (by * TELE_OUT + bx) * 3;
    out[o] = r / 255; out[o + 1] = g / 255; out[o + 2] = b / 255;
  }
  void TELE_H;
  return out;
}

/**
 * 관측 → 1298차원 입력. src = { ranging(48, 현재 틱), prevRanging(48|null), speed(m/s, 휠 센서), navTurn, image(RGB [광각|망원]|null) }
 * inputs: 이 단계에서 쓰는 입력 묶음 이름 목록 (그 외 묶음은 0)
 */
export function buildEvoInput(src, inputs, out = new Float32Array(EVO_IN)) {
  out.fill(0);
  for (const k of inputs) {
    const [a] = SEG[k];
    if (k === 'ranging') out.set(src.ranging.subarray ? src.ranging.subarray(0, EVO_RANGING_N) : src.ranging.slice(0, EVO_RANGING_N), a);
    else if (k === 'speed') out[a] = src.speed / CONFIG.vehicle.maxSpeed;
    else if (k === 'nav') out[a] = src.navTurn || 0;
    else if (k === 'camera') { if (src.image) downsampleCamera(src.image, out, a); }
    else if (k === 'tele') { if (src.image) cropTele(src.image, out, a); }
    else if (k === 'delta') { if (src.prevRanging) for (let i = 0; i < EVO_RANGING_N; i++) out[a + i] = src.ranging[i] - src.prevRanging[i]; }
  }
  return out;
}

export class EvoBrain {
  constructor(params = null, inputs = null, layers = EVO_LAYERS) {
    this.layers = layers.slice();
    this.n = paramCount(layers);
    this.params = params || new Float32Array(this.n);
    if (this.params.length !== this.n) throw new Error(`파라미터 수 불일치: ${this.params.length} ≠ ${this.n}`);
    this.acts = layers.slice(1).map((m) => new Float32Array(m));
    this.ranges = inputs ? inputRanges(inputs) : [[0, layers[0]]];   // 첫 층은 활성 입력 열만 계산 (나머지 입력은 0)
  }

  // 초기 가중치: 활성 입력 열과 은닉층은 N(0, 1/fan_in), 비활성 입력 열은 0, 편향 0
  static randomParams(gauss, inputs, layers = EVO_LAYERS) {
    const p = new Float32Array(paramCount(layers));
    const nin = layers[0], h = layers[1];
    const ranges = inputRanges(inputs);
    const fanIn = ranges.reduce((s, [a, b]) => s + b - a, 0), s0 = 1 / Math.sqrt(fanIn);
    for (let j = 0; j < h; j++) for (const [a, b] of ranges) for (let i = a; i < b; i++) p[j * nin + i] = gauss() * s0;
    let o = nin * h + h;
    for (let l = 1; l < layers.length - 1; l++) {
      const ni = layers[l], no = layers[l + 1], s = 1 / Math.sqrt(ni);
      for (let i = 0; i < ni * no; i++) p[o++] = gauss() * s;
      o += no;
    }
    return p;
  }

  forward(x) {
    const P = this.params, L = this.layers;
    let inp = x, o = 0;
    for (let l = 0; l < L.length - 1; l++) {
      const nin = L[l], nout = L[l + 1], out = this.acts[l], bOff = o + nin * nout;
      for (let j = 0; j < nout; j++) {
        let s = P[bOff + j];
        const w = o + j * nin;
        if (l === 0) { for (const [a, b] of this.ranges) for (let i = a; i < b; i++) s += P[w + i] * inp[i]; }
        else for (let i = 0; i < nin; i++) s += P[w + i] * inp[i];
        out[j] = Math.tanh(s);
      }
      o = bOff + nout;
      inp = out;
    }
    return inp;
  }
  act(x) {
    const y = this.forward(x);
    return { steer: y[0], throttle: y[1] > 0 ? y[1] : 0, brake: y[2] > 0 ? y[2] : 0 };
  }
}

// ---------------------------------------------------------- JSON 직렬화 ----
export function f32ToB64(a) {
  const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
export function b64ToF32(b64) {
  const s = atob(b64), u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Float32Array(u8.buffer);
}
export function brainToJSON(params, meta = {}) {
  return { format: EVO_FORMAT, version: 2, layers: EVO_LAYERS, segments: SEG, ...meta, params: f32ToB64(params) };
}
// v2(1298입력) 가중치 → v3(270입력): ranging·speed·nav·delta 열은 그대로 옮기고, 카메라·망원 열은 버림
//  (1단계 모델은 카메라·망원 가중치가 0이라 손실 없음 · dropped = 버린 0이 아닌 가중치 수)
export const V2_LAYERS = [1298, 64, 32, 3];
const V2_SEG = { ranging: [0, 48], speed: [48, 49], nav: [49, 50], camera: [50, 818], tele: [818, 1250], delta: [1250, 1298] };
export function migrateV2(p2) {
  if (p2.length !== paramCount(V2_LAYERS)) throw new Error('v2 파라미터 수가 아닙니다');
  const p3 = new Float32Array(paramCount()), H = EVO_LAYERS[1], n2 = V2_LAYERS[0], n3 = EVO_IN;
  let dropped = 0;
  for (let j = 0; j < H; j++) {
    for (const k of ['ranging', 'speed', 'nav', 'delta']) { const [a2, b2] = V2_SEG[k], [a3] = SEG[k]; for (let i = 0; i < b2 - a2; i++) p3[j * n3 + a3 + i] = p2[j * n2 + a2 + i]; }
    for (const k of ['camera', 'tele']) { const [a2, b2] = V2_SEG[k]; for (let i = a2; i < b2; i++) if (p2[j * n2 + i] !== 0) dropped++; }
  }
  p3.set(p2.subarray(n2 * H), n3 * H);   // 첫 층 편향 + 이후 층은 같은 배치
  return { params: p3, dropped };
}
export function brainFromJSON(obj) {
  if (obj && obj.format === EVO_FORMAT_V2) return migrateV2(b64ToF32(obj.params)).params;   // v2 파일 자동 변환
  if (!obj || obj.format !== EVO_FORMAT) throw new Error(obj && obj.format === 'vfsd-evo-brain' ? '구버전(v1, 818입력) 챔피언 파일입니다. 현재 엔진과 입력 구조가 달라 불러올 수 없습니다' : '자가진화 챔피언 파일이 아닙니다');
  if (JSON.stringify(obj.layers) !== JSON.stringify(EVO_LAYERS)) throw new Error(`신경망 구조가 다릅니다: ${JSON.stringify(obj.layers)}`);
  const p = b64ToF32(obj.params);
  if (p.length !== paramCount()) throw new Error('파라미터 수가 맞지 않습니다');
  return p;
}
