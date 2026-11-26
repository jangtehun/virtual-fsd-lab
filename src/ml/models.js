// ============================================================================
//  신경망 정의 (TensorFlow.js)
//  1) 실험용 AI: 광각 카메라 CNN + 망원 카메라 CNN + LiDAR/Radar MLP + GPS/IMU MLP (3프레임 스태킹) → Concatenate
//     → 제어 [조향, 가속, 제동] + 보조 인지 헤드 [차선 오차, 곡률, TTC 근접도 | 신호 none/red/yellow/green]
//       + 미래 조향 [0.4초, 0.8초 뒤]
//  2) NPC 공통 모델: 중간 수준 인지 특징(차선 오차, 선행차 간격 등) → MLP → [조향, 가속, 제동]
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { IMG_W, IMG_H, TELE_W, TELE_H, RANGING_IN, STATE_IN, STACK } from '../sensors/sensorSuite.js';
import { CONFIG } from '../config.js';

// ----------------------------------------------------------------------------
// 종방향 출력: "원하는 가속도" → 가속/제동 페달 (고정 수식, 학습 파라미터 없음)
//  AI는 상황에 맞는 가속도 a 하나만 판단하고(정규화 tanh, ×ACCEL_SCALE m/s²),
//  페달 배분은 전문가와 똑같은 물리 변환(accelToPedals: 주행 저항 보상 → 가속/제동 분리)이 맡는다.
//  속도 v는 GPS/IMU 입력(현재 프레임 속도)에서 읽는다 → 정답 정보 사용 없음.
//  "1초 뒤 목표 속도" = v + a·1s 로 HUD에 표시.
// ----------------------------------------------------------------------------
export const ACCEL_SCALE = 7;             // 정규화 가속도 1 = 7 m/s² (최대 제동 감속과 같음)
export class AccelToPedals extends tf.layers.Layer {
  static className = 'AccelToPedals';
  constructor(cfg = {}) {
    super(cfg);
    this.maxSpeed = cfg.maxSpeed ?? CONFIG.vehicle.maxSpeed;
    this.maxAccel = cfg.maxAccel ?? CONFIG.vehicle.maxAccel;
    this.maxBrake = cfg.maxBrake ?? CONFIG.vehicle.maxBrake;
    this.drag = cfg.drag ?? CONFIG.vehicle.drag;
  }
  computeOutputShape(shapes) { return [shapes[0][0], 2]; }
  call(inputs) {
    return tf.tidy(() => {
      const [a, st] = Array.isArray(inputs) ? inputs : [inputs];
      const v = st.slice([0, 0], [-1, 1]).mul(this.maxSpeed);                  // 현재 속도 (m/s)
      const resist = v.mul(this.drag).add(tf.step(v.sub(0.05)).mul(0.15));    // 전문가 accelToPedals와 동일
      const need = a.mul(ACCEL_SCALE).add(resist);
      const thr = need.div(this.maxAccel).clipByValue(0, 1);
      const brk = need.neg().div(this.maxBrake).clipByValue(0, 1);
      return tf.concat([thr, brk], 1);
    });
  }
  getConfig() { return { ...super.getConfig(), maxSpeed: this.maxSpeed, maxAccel: this.maxAccel, maxBrake: this.maxBrake, drag: this.drag }; }
}
tf.serialization.registerClass(AccelToPedals);
export const hasAccelHead = (model) => { try { model.getLayer('long_accel'); return true; } catch { return false; } };
// 페달 [가속, 제동] + 속도 → 정규화 가속도 (정답 레이블 변환·표시용, accelToPedals의 역변환)
export function pedalsToAccel(thr, brk, v) {
  const V = CONFIG.vehicle, resist = V.drag * v + (v > 0.05 ? 0.15 : 0);
  const need = thr > 0 ? thr * V.maxAccel : -brk * V.maxBrake;
  return (need - resist) / ACCEL_SCALE;
}

// 출력 배치: [0..2] 제어, [3..5] 보조 회귀(tanh), [6..9] 신호 분류(softmax), [10..11] 미래 조향 [0.4초, 0.8초 뒤](tanh)
export const AI_CTRL_N = 3, AI_AUX_REG_N = 3, AI_LIGHT_N = 4, AI_FUT_N = 2;
export const AI_FUT_IDX = AI_CTRL_N + AI_AUX_REG_N + AI_LIGHT_N;     // 10
export const AI_OUT_N = AI_FUT_IDX + AI_FUT_N;                        // 12
// 저장된 모델이 현재 입력/출력 형식과 호환되는지 판별하는 형식 문자열
export const AI_MODEL_FORMAT = `stack${STACK}-r${RANGING_IN}-s${STATE_IN}-tele${TELE_W}-out${AI_OUT_N}`;
// 4단계(망원 카메라 이전) 모델: 입력 3개 [광각, LiDAR/Radar, 상태], 출력 10 (미래 조향 없음) → 추론·벤치마크 전용으로 허용
export function aiModelLegacyStage4(model) {
  try {
    if (model.inputs.length !== 3) return false;
    const [, r, s] = model.inputs.map((x) => x.shape);
    return r[1] === RANGING_IN && s[1] === STATE_IN && model.outputs[0].shape[1] === AI_FUT_IDX;
  } catch { return false; }
}
export function aiModelCompatible(model) {
  try {
    if (model.inputs.length === 3) {   // 망원 입력 없는 현행 모델 (CONFIG.train.teleInput = false)
      const [, r, s] = model.inputs.map((x) => x.shape);
      return r[1] === RANGING_IN && s[1] === STATE_IN && model.outputs[0].shape[1] === AI_OUT_N;
    }
    if (model.inputs.length !== 4) return false;
    const [, r, s, t] = model.inputs.map((x) => x.shape);
    return r[1] === RANGING_IN && s[1] === STATE_IN && t[1] === TELE_H && t[2] === TELE_W && model.outputs[0].shape[1] === AI_OUT_N;
  } catch { return false; }
}

export function createAIModel() {
  const img = tf.input({ shape: [IMG_H, IMG_W, 3], name: 'camera' });
  const rng = tf.input({ shape: [RANGING_IN], name: 'lidar_radar' });
  const st = tf.input({ shape: [STATE_IN], name: 'gps_imu_nav' });
  const useTele = CONFIG.train.teleInput !== false;
  const tele = useTele ? tf.input({ shape: [TELE_H, TELE_W, 3], name: 'tele' }) : null;

  // 카메라 CNN (3 Conv)
  let x = tf.layers.conv2d({ filters: 16, kernelSize: 5, strides: 2, padding: 'same', activation: 'relu', name: 'cam_conv1' }).apply(img);
  x = tf.layers.conv2d({ filters: 32, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu', name: 'cam_conv2' }).apply(x);
  x = tf.layers.conv2d({ filters: 48, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu', name: 'cam_conv3' }).apply(x);
  x = tf.layers.flatten().apply(x);
  x = tf.layers.dropout({ rate: 0.2 }).apply(x);
  x = tf.layers.dense({ units: 96, activation: 'relu', name: 'cam_feat' }).apply(x);

  // LiDAR + Radar
  let r = tf.layers.dense({ units: 64, activation: 'relu', name: 'rng_d1' }).apply(rng);
  r = tf.layers.dense({ units: 32, activation: 'relu', name: 'rng_d2' }).apply(r);

  // GPS / IMU / 내비 명령
  let s = tf.layers.dense({ units: 32, activation: 'relu', name: 'st_d1' }).apply(st);

  // 망원 카메라 (신호등·원거리 확대): 경량 Conv 2층 16 → 24 (표준 conv2d/dense만 사용: 모바일 WebGL 셰이더 안정성)
  let t = null;
  if (useTele) {
    t = tf.layers.conv2d({ filters: 16, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu', name: 'tele_conv1' }).apply(tele);
    t = tf.layers.conv2d({ filters: 24, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu', name: 'tele_conv2' }).apply(t);
    t = tf.layers.flatten({ name: 'tele_flat' }).apply(t);
    t = tf.layers.dense({ units: 48, activation: 'relu', name: 'tele_feat' }).apply(t);
  }

  let h = tf.layers.concatenate({ name: 'fusion' }).apply(useTele ? [x, r, s, t] : [x, r, s]);
  h = tf.layers.dense({ units: 128, activation: 'relu', name: 'fuse_d1' }).apply(h);
  h = tf.layers.dense({ units: 64, activation: 'relu', name: 'fuse_d2' }).apply(h);
  const steer = tf.layers.dense({ units: 1, activation: 'tanh', name: 'steer' }).apply(h);
  // 종방향: 'accel'(기본) = 원하는 가속도 1개 → 고정 변환으로 페달, 'pedals' = 가속·제동 페달 직접 출력(구방식)
  const pedals = CONFIG.train.longitudinal === 'accel'
    ? new AccelToPedals({ name: 'pedals' }).apply([tf.layers.dense({ units: 1, activation: 'tanh', name: 'long_accel' }).apply(h), st])
    : tf.layers.dense({ units: 2, activation: 'sigmoid', name: 'pedals' }).apply(h);
  const controls = tf.layers.concatenate({ name: 'controls' }).apply([steer, pedals]);
  // 보조 인지 헤드: 같은 융합 특징에서 분기 → 시각·거리 특징 추출을 강화하고 AI의 상황 인식을 관찰 가능하게
  const auxReg = tf.layers.dense({ units: AI_AUX_REG_N, activation: 'tanh', name: 'aux_reg' }).apply(h);
  const auxLight = tf.layers.dense({ units: AI_LIGHT_N, activation: 'softmax', name: 'aux_light' }).apply(h);
  // 미래 조향 보조 타깃: 0.4초·0.8초 뒤 전문가 조향 → 전방 곡률에 대한 선제적 조향 표현 학습
  const steerFut = tf.layers.dense({ units: AI_FUT_N, activation: 'tanh', name: 'steer_future' }).apply(h);
  const out = tf.layers.concatenate({ name: 'multitask' }).apply([controls, auxReg, auxLight, steerFut]);
  return tf.model({ inputs: useTele ? [img, rng, st, tele] : [img, rng, st], outputs: out, name: 'experimental_ai' });
}

export const NPC_FEAT_N = 20;
export function createNPCModel() {
  const inp = tf.input({ shape: [NPC_FEAT_N], name: 'npc_features' });
  let h = tf.layers.dense({ units: 64, activation: 'relu', name: 'npc_d1' }).apply(inp);
  h = tf.layers.dense({ units: 64, activation: 'relu', name: 'npc_d2' }).apply(h);
  const steer = tf.layers.dense({ units: 1, activation: 'tanh', name: 'npc_steer' }).apply(h);
  const pedals = tf.layers.dense({ units: 2, activation: 'sigmoid', name: 'npc_pedals' }).apply(h);
  const out = tf.layers.concatenate({ name: 'npc_controls' }).apply([steer, pedals]);
  return tf.model({ inputs: inp, outputs: out, name: 'npc_common' });
}

export function countParams(model) { return model.countParams(); }

// 학습된 NPC 모델 가중치를 JS 배열로 추출 → 여러 NPC 배치 추론을 GPU 동기화 없이 빠르게 수행.
// (TF 모델과 완전히 동일한 연산: Dense → ReLU → Dense → ReLU → tanh/sigmoid 헤드)
export function extractMLP(model) {
  const get = (name) => {
    const l = model.getLayer(name);
    const [k, b] = l.getWeights();
    return { W: k.dataSync().slice(), b: b.dataSync().slice(), inDim: k.shape[0], outDim: k.shape[1] };
  };
  return { d1: get('npc_d1'), d2: get('npc_d2'), steer: get('npc_steer'), pedals: get('npc_pedals') };
}

function dense(layer, x, act) {
  const { W, b, inDim, outDim } = layer;
  const y = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) {
    let s = b[j];
    for (let i = 0; i < inDim; i++) s += x[i] * W[i * outDim + j];
    y[j] = act === 'relu' ? (s > 0 ? s : 0) : act === 'tanh' ? Math.tanh(s) : act === 'sigmoid' ? 1 / (1 + Math.exp(-s)) : s;
  }
  return y;
}
export function mlpForward(m, x) {
  const h1 = dense(m.d1, x, 'relu');
  const h2 = dense(m.d2, h1, 'relu');
  const st = dense(m.steer, h2, 'tanh');
  const pd = dense(m.pedals, h2, 'sigmoid');
  return [st[0], pd[0], pd[1]];
}
