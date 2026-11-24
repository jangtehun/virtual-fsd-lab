// ============================================================================
//  학습 루프 (실제 가중치 업데이트: Adam + 가중 MSE)
//  - 매 배치마다 tf.nextFrame()으로 브라우저에 제어권을 돌려줘 화면이 멈추지 않는다.
//  - Train / Validation 손실을 분리해 기록한다.
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { CONFIG } from '../config.js';
import { rng } from '../util/math.js';
import { IMG_W, IMG_H, RANGING_N, VEC_N } from '../sensors/sensorSuite.js';

function makeBuffers(dataset, B) {
  return {
    img: dataset.imgSize ? new Float32Array(B * dataset.imgSize) : null,
    vec: new Float32Array(B * dataset.vecDim),
    y: new Float32Array(B * dataset.outDim),
    w: new Float32Array(B),
  };
}

// 데이터셋 배치를 모델 입력 텐서로 변환
function toInputs(kind, buf, B) {
  if (kind === 'ai') {
    const img = tf.tensor4d(buf.img.subarray(0, B * IMG_W * IMG_H * 3), [B, IMG_H, IMG_W, 3]);
    const v = tf.tensor2d(buf.vec.subarray(0, B * VEC_N), [B, VEC_N]);
    const r = v.slice([0, 0], [B, RANGING_N]);
    const s = v.slice([0, RANGING_N], [B, VEC_N - RANGING_N]);
    v.dispose();
    return [img, r, s];
  }
  return [tf.tensor2d(buf.vec.subarray(0, B * buf.vec.length / buf.w.length), [B, buf.vec.length / buf.w.length])];
}

// 가중 MSE: 조향 손실에 가중치, 샘플 가중치(사고/교정 데이터 우선) 적용
function weightedMSE(pred, y, w, steerW) {
  const cw = tf.tensor1d([steerW, 1, 1]);
  const per = tf.sum(tf.mul(tf.square(tf.sub(pred, y)), cw), 1).div(steerW + 2);
  const wn = w ? tf.div(w, tf.mean(w).add(1e-6)) : null;
  return wn ? tf.mean(tf.mul(per, wn)) : tf.mean(per);
}

// 행동 복제의 '관성 문제' 완화: 정지 대기 프레임(속도≈0, 제동)은 낮추고 출발 프레임은 높인다
export function balanceWeights(buf, B) {
  for (let b = 0; b < B; b++) {
    const speed = buf.vec[b * VEC_N + RANGING_N];      // 정규화 속도
    const thr = buf.y[b * 3 + 1], brk = buf.y[b * 3 + 2];
    if (speed < 0.03 && brk > 0.2) buf.w[b] *= 0.3;
    else if (speed < 0.25 && thr > 0.2) buf.w[b] *= 3.0;
  }
}

function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = rng.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }

export async function evaluateLoss(model, kind, dataset, indices, steerW) {
  if (!indices.length) return NaN;
  const max = CONFIG.train.valMaxSamples;
  const idx = indices.length > max ? shuffle(indices.slice()).slice(0, max) : indices;
  const B = 128;
  const buf = makeBuffers(dataset, B);
  let sum = 0, n = 0;
  for (let i = 0; i < idx.length; i += B) {
    const part = idx.slice(i, i + B);
    dataset.fillBatch(part, buf, 0);
    const l = tf.tidy(() => {
      const xs = toInputs(kind, buf, part.length);
      const pred = model.apply(kind === 'ai' ? xs : xs[0], { training: false });
      const y = tf.tensor2d(buf.y.subarray(0, part.length * 3), [part.length, 3]);
      return weightedMSE(pred, y, null, steerW);
    });
    sum += (await l.data())[0] * part.length; n += part.length;
    l.dispose();
    await tf.nextFrame();
  }
  return sum / n;
}

/**
 * 학습 실행
 * opts: { model, kind, dataset, epochs, batchSize, lr, onBatch(p), onEpoch(rec), shouldStop(),
 *         focusIdx (우선 학습 인덱스), focusFrac, maxBatches (빠른 교정 학습용) }
 */
export async function train(opts) {
  const { model, kind, dataset } = opts;
  const epochs = opts.epochs ?? CONFIG.train.epochs;
  const B = opts.batchSize ?? CONFIG.train.batchSize;
  const steerW = kind === 'ai' ? CONFIG.train.steerLossWeight : 1.5;
  const optimizer = tf.train.adam(opts.lr ?? CONFIG.train.learningRate);
  const vars = model.trainableWeights.map((w) => w.read());
  const { train: trainIdx, val: valIdx } = dataset.splitIndices();
  if (trainIdx.length < B) { optimizer.dispose(); throw new Error(`학습 데이터 부족 (${trainIdx.length}개). 최소 ${B}개 이상 필요`); }
  const buf = makeBuffers(dataset, B);
  const bright = kind === 'ai' ? CONFIG.train.augmentBrightness : 0;
  const history = [];
  const focus = opts.focusIdx && opts.focusIdx.length ? opts.focusIdx : null;
  const focusN = focus ? Math.max(1, Math.round(B * (opts.focusFrac ?? 0.4))) : 0;
  const batchesPerEpoch = opts.maxBatches ?? Math.floor(trainIdx.length / B);
  let stopped = false;

  const syncK = Math.max(1, CONFIG.train.syncEveryBatches);
  for (let ep = 0; ep < epochs && !stopped; ep++) {
    const order = shuffle(trainIdx.slice());
    let sum = 0, cnt = 0;
    const pend = [];
    const flush = async () => {
      const st = tf.stack(pend);
      const v = await st.data();
      st.dispose(); pend.forEach((t) => t.dispose()); pend.length = 0;
      for (const x of v) { sum += x; cnt++; }
      return v[v.length - 1];
    };
    for (let b = 0; b < batchesPerEpoch; b++) {
      if (opts.shouldStop && opts.shouldStop()) { stopped = true; break; }
      let part;
      if (focus) {
        part = [];
        for (let k = 0; k < focusN; k++) part.push(focus[rng.int(focus.length)]);
        for (let k = focusN; k < B; k++) part.push(order[(b * B + k) % order.length]);
      } else part = order.slice(b * B, b * B + B);
      if (part.length < B) break;
      dataset.fillBatch(part, buf, bright);
      if (kind === 'ai') balanceWeights(buf, B);
      const lossT = tf.tidy(() => {
        const xs = toInputs(kind, buf, B);
        const y = tf.tensor2d(buf.y, [B, 3]);
        const w = tf.tensor1d(buf.w);
        return optimizer.minimize(() => {
          const pred = model.apply(kind === 'ai' ? xs : xs[0], { training: true });
          return weightedMSE(pred, y, w, steerW);
        }, true, vars);
      });
      // 손실 값은 K배치마다 한 번에 읽는다 (GPU 동기화 횟수 감소 → GPU가 배치를 연속 처리)
      pend.push(lossT);
      if (pend.length >= syncK || b === batchesPerEpoch - 1) {
        const r = await flush();
        if (opts.onBatch) opts.onBatch({ epoch: ep + 1, epochs, batch: b + 1, batches: batchesPerEpoch, loss: r });
      }
    }
    if (pend.length) await flush();
    if (!cnt) break;
    const valLoss = opts.skipVal ? NaN : await evaluateLoss(model, kind, dataset, valIdx, steerW);
    const rec = { epoch: ep + 1, train: sum / cnt, val: valLoss, nTrain: trainIdx.length, nVal: valIdx.length };
    history.push(rec);
    if (opts.onEpoch) opts.onEpoch(rec);
  }
  optimizer.dispose();
  return { history, stopped, nTrain: trainIdx.length, nVal: valIdx.length };
}
