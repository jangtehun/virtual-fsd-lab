// ============================================================================
//  자가진화 AI의 뇌 v2: 순수 Float32Array MLP + 단계별 입력 확장 (가중치 계승)
//
//  전체 입력 1298차원 (오직 차량 센서 · 내비 명령, 시뮬레이터 내부 정답값 없음):
//    ranging [0, 48)      LiDAR 28 (최대 거리 정규화) + Radar 5×[존재, 거리, 방위, 상대속도]
//    speed   [48]         휠 속도 / 최고 속도
//    nav     [49]         내비 교차로 회전 명령 (좌 -1, 직진 0, 우 +1)
//    camera  [50, 818)    광각 64×64 RGB → 16×16 블록 평균 (0~1)
//    tele    [818, 1250)  망원 32×32 RGB 중 전방 상단 중앙 12×12 생픽셀 크롭 (신호등)
//    delta   [1250, 1298) ranging(t) − ranging(t−1): 끼어들기·급정거 등 횡·종방향 변화
//  단계마다 쓰는 입력 묶음만 채우고 나머지는 0. 새 묶음의 첫 층 가중치는 0에서 시작 →
//  승격 직후 출력이 이전 단계와 완전히 같다 (차선 유지 능력 보존). ES는 '활성' 파라미터만 변이·갱신한다.
//  구조: 1298 → Dense(64, tanh) → Dense(32, tanh) → Dense(3, tanh) = [조향, 가속, 제동]
// ============================================================================
import { CONFIG } from '../config.js';
import { IMG_W, IMG_H, WIDE_SIZE, TELE_W, TELE_H, LIDAR_N, RADAR_N, RADAR_F } from '../sensors/sensorSuite.js';

export const EVO_CAM = 16;
export const EVO_CAM_N = EVO_CAM * EVO_CAM * 3;                  // 768
export const EVO_RANGING_N = LIDAR_N + RADAR_N * RADAR_F;        // 48
export const TELE_CROP = 12, TELE_CROP_N = TELE_CROP * TELE_CROP * 3;   // 432
export const TELE_CROP_R0 = 4, TELE_CROP_C0 = (TELE_W - TELE_CROP) >> 1; // 상단 중앙 (행 4~15 ≈ 전방 20~60m 신호등 높이)

const SEG_SIZES = [['ranging', EVO_RANGING_N], ['speed', 1], ['nav', 1], ['camera', EVO_CAM_N], ['tele', TELE_CROP_N], ['delta', EVO_RANGING_N]];
export const SEG = {};
let _o = 0;
for (const [k, n] of SEG_SIZES) { SEG[k] = [_o, _o + n]; _o += n; }
export const EVO_IN = _o;                                          // 1298
export const EVO_LAYERS = [EVO_IN, 64, 32, 3];
export const EVO_FORMAT = 'vfsd-evo-brain-v2';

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

// 64×64 RGB(uint8, 행 0 = 위) → 16×16 RGB 블록 평균 (0~1)
export function downsampleCamera(rgb, out, off = 0) {
  const f = IMG_W / EVO_CAM, g = IMG_H / EVO_CAM, k = 1 / (255 * f * g);
  for (let by = 0; by < EVO_CAM; by++) for (let bx = 0; bx < EVO_CAM; bx++) {
    let r = 0, gg = 0, b = 0;
    for (let y = by * g; y < (by + 1) * g; y++) {
      let p = (y * IMG_W + bx * f) * 3;
      for (let x = 0; x < f; x++, p += 3) { r += rgb[p]; gg += rgb[p + 1]; b += rgb[p + 2]; }
    }
    const o = off + (by * EVO_CAM + bx) * 3;
    out[o] = r * k; out[o + 1] = gg * k; out[o + 2] = b * k;
  }
  return out;
}
// 망원 32×32 RGB(관측 이미지의 WIDE_SIZE 이후) → 상단 중앙 12×12 생픽셀 (0~1)
export function cropTele(image, out, off) {
  for (let y = 0; y < TELE_CROP; y++) for (let x = 0; x < TELE_CROP; x++) {
    const p = WIDE_SIZE + ((TELE_CROP_R0 + y) * TELE_W + TELE_CROP_C0 + x) * 3, o = off + (y * TELE_CROP + x) * 3;
    out[o] = image[p] / 255; out[o + 1] = image[p + 1] / 255; out[o + 2] = image[p + 2] / 255;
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
export function brainFromJSON(obj) {
  if (!obj || obj.format !== EVO_FORMAT) throw new Error(obj && obj.format === 'vfsd-evo-brain' ? '구버전(v1, 818입력) 챔피언 파일입니다. v2 엔진과 입력 구조가 달라 불러올 수 없습니다' : '자가진화 v2 챔피언 파일이 아닙니다');
  if (JSON.stringify(obj.layers) !== JSON.stringify(EVO_LAYERS)) throw new Error(`신경망 구조가 다릅니다: ${JSON.stringify(obj.layers)}`);
  const p = b64ToF32(obj.params);
  if (p.length !== paramCount()) throw new Error('파라미터 수가 맞지 않습니다');
  return p;
}
