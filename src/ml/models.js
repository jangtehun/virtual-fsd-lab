// ============================================================================
//  신경망 정의 (TensorFlow.js)
//  1) 실험용 AI: 카메라 CNN + LiDAR/Radar MLP + GPS/IMU MLP → Concatenate → [조향, 가속, 제동]
//  2) NPC 공통 모델: 중간 수준 인지 특징(차선 오차, 선행차 간격 등) → MLP → [조향, 가속, 제동]
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { IMG_W, IMG_H, RANGING_N, STATE_N } from '../sensors/sensorSuite.js';

export function createAIModel() {
  const img = tf.input({ shape: [IMG_H, IMG_W, 3], name: 'camera' });
  const rng = tf.input({ shape: [RANGING_N], name: 'lidar_radar' });
  const st = tf.input({ shape: [STATE_N], name: 'gps_imu_nav' });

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

  let h = tf.layers.concatenate({ name: 'fusion' }).apply([x, r, s]);
  h = tf.layers.dense({ units: 128, activation: 'relu', name: 'fuse_d1' }).apply(h);
  h = tf.layers.dense({ units: 64, activation: 'relu', name: 'fuse_d2' }).apply(h);
  const steer = tf.layers.dense({ units: 1, activation: 'tanh', name: 'steer' }).apply(h);
  const pedals = tf.layers.dense({ units: 2, activation: 'sigmoid', name: 'pedals' }).apply(h);
  const out = tf.layers.concatenate({ name: 'controls' }).apply([steer, pedals]);
  return tf.model({ inputs: [img, rng, st], outputs: out, name: 'experimental_ai' });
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
