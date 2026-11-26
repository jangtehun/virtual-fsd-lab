// ============================================================================
//  자가진화 AI의 뇌: 순수 Float32Array MLP (TensorFlow.js 미사용, 역전파 없음)
//
//  입력 (오직 차량 센서, 시뮬레이터 내부 정답값 없음) — EVO_IN = 818차원
//    [0, 768)    전방 광각 카메라 64×64 RGB → 16×16 RGB 평균 다운샘플 (0~1)
//    [768, 796)  LiDAR 거리 28개 (최대 거리로 정규화, 0~1)
//    [796, 816)  Radar 객체 5개 × [존재, 거리, 방위, 상대속도] (센서 정규화 값)
//    [816]       휠 속도 / 최고 속도
//    [817]       내비 교차로 회전 명령 navTurn (좌 -1, 직진 0, 우 +1)
//  구조: 818 → Dense(64, tanh) → Dense(32, tanh) → Dense(3, tanh) = [조향, 가속, 제동]
//  가속·제동은 tanh 출력의 양수 부분만 페달 값으로 쓴다 (max(0, ·)).
//  운전 규칙(빨간불이면 정지 등)은 어디에도 없다 — 가중치는 오직 보상으로 진화한다.
// ============================================================================
import { CONFIG } from '../config.js';
import { IMG_W, IMG_H, LIDAR_N, RADAR_N, RADAR_F } from '../sensors/sensorSuite.js';

export const EVO_CAM = 16;                                   // 다운샘플 해상도 (16×16)
export const EVO_CAM_N = EVO_CAM * EVO_CAM * 3;              // 768
export const EVO_RANGING_N = LIDAR_N + RADAR_N * RADAR_F;    // 48
export const EVO_IN = EVO_CAM_N + EVO_RANGING_N + 2;         // 818
export const EVO_LAYERS = [EVO_IN, 64, 32, 3];

export function paramCount(layers = EVO_LAYERS) {
  let n = 0;
  for (let i = 0; i < layers.length - 1; i++) n += layers[i] * layers[i + 1] + layers[i + 1];
  return n;
}

// 64×64 RGB(uint8, 행 0 = 위) → 16×16 RGB 블록 평균, 0~1. out[off..off+768)
export function downsampleCamera(rgb, out, off = 0) {
  const f = IMG_W / EVO_CAM, g = IMG_H / EVO_CAM, k = 1 / (255 * f * g);
  for (let by = 0; by < EVO_CAM; by++) {
    for (let bx = 0; bx < EVO_CAM; bx++) {
      let r = 0, gg = 0, b = 0;
      for (let y = by * g; y < (by + 1) * g; y++) {
        let p = (y * IMG_W + bx * f) * 3;
        for (let x = 0; x < f; x++, p += 3) { r += rgb[p]; gg += rgb[p + 1]; b += rgb[p + 2]; }
      }
      const o = off + (by * EVO_CAM + bx) * 3;
      out[o] = r * k; out[o + 1] = gg * k; out[o + 2] = b * k;
    }
  }
  return out;
}

/**
 * 센서 관측(SensorSuite.read 결과) + 내비 회전 명령 → 818차원 입력.
 * obs.image: [광각 | 망원] RGB (광각 부분만 사용), obs.vec: 현재 프레임 Ranging이 맨 앞 (LiDAR 정규화 + Radar 특징)
 */
export function buildEvoInput(obs, navTurn, out = new Float32Array(EVO_IN)) {
  downsampleCamera(obs.image, out, 0);
  for (let i = 0; i < EVO_RANGING_N; i++) out[EVO_CAM_N + i] = obs.vec[i];
  out[EVO_CAM_N + EVO_RANGING_N] = obs.imu.speed / CONFIG.vehicle.maxSpeed;
  out[EVO_CAM_N + EVO_RANGING_N + 1] = navTurn || 0;
  return out;
}

export class EvoBrain {
  constructor(params = null, layers = EVO_LAYERS) {
    this.layers = layers.slice();
    this.n = paramCount(layers);
    this.params = params || new Float32Array(this.n);
    if (this.params.length !== this.n) throw new Error(`파라미터 수 불일치: ${this.params.length} ≠ ${this.n}`);
    this.acts = layers.slice(1).map((m) => new Float32Array(m));
  }

  // 초기 가중치: N(0, 1/fan_in) (tanh 포화 방지), 편향 0
  static randomParams(gauss, layers = EVO_LAYERS) {
    const p = new Float32Array(paramCount(layers));
    let o = 0;
    for (let l = 0; l < layers.length - 1; l++) {
      const nin = layers[l], nout = layers[l + 1], s = 1 / Math.sqrt(nin);
      for (let i = 0; i < nin * nout; i++) p[o++] = gauss() * s;
      o += nout;
    }
    return p;
  }

  // 순전파: 가중치 행렬은 [출력 j][입력 i] 행 우선 저장 → 출력별 내적
  forward(x) {
    const P = this.params, L = this.layers;
    let inp = x, o = 0;
    for (let l = 0; l < L.length - 1; l++) {
      const nin = L[l], nout = L[l + 1], out = this.acts[l];
      const bOff = o + nin * nout;
      for (let j = 0; j < nout; j++) {
        let s = P[bOff + j], w = o + j * nin;
        for (let i = 0; i < nin; i++) s += P[w + i] * inp[i];
        out[j] = Math.tanh(s);
      }
      o = bOff + nout;
      inp = out;
    }
    return inp;
  }

  // 신경망 출력 → 차량 제어 (가공 없음: 조향 = 출력, 페달 = 양수 부분)
  act(x) {
    const y = this.forward(x);
    return { steer: y[0], throttle: y[1] > 0 ? y[1] : 0, brake: y[2] > 0 ? y[2] : 0 };
  }
}

// ---------------------------------------------------------- JSON 직렬화 ----
// Float32Array → base64 (JSON 파일 크기 ≈ 파라미터 수 × 4 × 4/3 바이트)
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
  return { format: 'vfsd-evo-brain', version: 1, layers: EVO_LAYERS, input: { camera: `${EVO_CAM}x${EVO_CAM}x3`, ranging: EVO_RANGING_N, extra: ['speed', 'navTurn'] }, ...meta, params: f32ToB64(params) };
}
export function brainFromJSON(obj) {
  if (!obj || obj.format !== 'vfsd-evo-brain') throw new Error('자가진화 챔피언 파일이 아닙니다');
  if (JSON.stringify(obj.layers) !== JSON.stringify(EVO_LAYERS)) throw new Error(`신경망 구조가 다릅니다: ${JSON.stringify(obj.layers)} (현재 ${JSON.stringify(EVO_LAYERS)})`);
  const p = b64ToF32(obj.params);
  if (p.length !== paramCount()) throw new Error('파라미터 수가 맞지 않습니다');
  return p;
}
