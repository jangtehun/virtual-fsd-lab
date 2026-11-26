// ============================================================================
//  학습 루프 (실제 가중치 업데이트: Adam + 가중 MSE)
//  - 손실은 N배치마다 한 번만 읽어 GPU 동기화를 줄이고, 그때 브라우저에 제어권을 돌려준다.
//  - Train / Validation 손실을 분리해 기록한다.
//  - 실험용 AI: 제어 손실 + 보조 인지 손실(회귀 MSE + 클래스 가중 신호 교차 엔트로피) + 미래 조향 MSE
//              + 가속·제동 동시 출력 페널티
//  - 증강: 광각·망원 밝기·대비 지터 ±15%, LiDAR/Radar 가우시안 노이즈 (좌우 반전 없음: 우측통행 보존)
//  - 학습이 끝나면 검증 손실이 가장 낮았던 에포크의 가중치로 복원 (과적합 방지)
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { maskVecInPlace } from './ablation.js';
import { CONFIG } from '../config.js';
import { rng } from '../util/math.js';
import { IMG_W, IMG_H, TELE_W, TELE_H, RANGING_IN, VEC_N, SPEED_IDX } from '../sensors/sensorSuite.js';
import { AI_CTRL_N, AI_AUX_REG_N, AI_LIGHT_N, AI_FUT_IDX, AI_FUT_N, hasAccelHead } from './models.js';

function makeBuffers(dataset, B) {
  const tele = dataset.teleSize || 0;
  return {
    img: dataset.imgSize ? new Float32Array(B * (dataset.imgSize - tele)) : null,
    tele: tele ? new Float32Array(B * tele) : null,
    vec: new Float32Array(B * dataset.vecDim),
    y: new Float32Array(B * dataset.outDim),
    w: new Float32Array(B),
  };
}

// 데이터셋 배치를 모델 입력 텐서로 변환
function toInputs(kind, buf, B, model = null) {
  if (kind === 'ai') {
    const img = tf.tensor4d(buf.img.subarray(0, B * IMG_W * IMG_H * 3), [B, IMG_H, IMG_W, 3]);
    maskVecInPlace(buf.vec, B);                                   // 입력 제거 실험 (기본 비활성)
    const v = tf.tensor2d(buf.vec.subarray(0, B * VEC_N), [B, VEC_N]);
    const r = v.slice([0, 0], [B, RANGING_IN]);
    const s = v.slice([0, RANGING_IN], [B, VEC_N - RANGING_IN]);
    v.dispose();
    if (buf.tele && !(model && model.inputs.length === 3)) return [img, r, s, tf.tensor4d(buf.tele.subarray(0, B * TELE_W * TELE_H * 3), [B, TELE_H, TELE_W, 3])];
    return [img, r, s];
  }
  return [tf.tensor2d(buf.vec.subarray(0, B * buf.vec.length / buf.w.length), [B, buf.vec.length / buf.w.length])];
}

// 샘플별 손실 구성요소
//  ctrl : 제어 손실. 'mse' = 조향·가속·제동 가중 MSE (검증 지표·구버전 비교용)
//         'bce' = 조향 MSE + 가속·제동은 이진 교차엔트로피(부드러운 정답) − 정답 엔트로피 (최솟값 0)
//               + 제동 정답이 있는 드문 프레임에 가중치 (brakePosWeight)
//         sigmoid 출력에 MSE를 쓰면 출력이 0 근처로 쏠렸을 때 기울기가 p(1−p)배로 사라져
//         제동 헤드가 "항상 0"에서 회복하지 못함 (1단계 실험: 9개 중 6개 모델). BCE의 기울기는 p − y라 사라지지 않음.
//  aux  : 보조 회귀 MSE + 0.5 × 신호 교차 엔트로피 (멀티태스크 모델일 때)
//  pedal: 가속 × 제동 (동시 인가 페널티)
const BCE_EPS = 1e-6;
function softBCE(p, y) {
  const pc = tf.clipByValue(p, BCE_EPS, 1 - BCE_EPS), yc = tf.clipByValue(y, BCE_EPS, 1 - BCE_EPS);
  const ce = tf.neg(tf.add(tf.mul(y, tf.log(pc)), tf.mul(tf.sub(1, y), tf.log(tf.sub(1, pc)))));
  const h = tf.neg(tf.add(tf.mul(yc, tf.log(yc)), tf.mul(tf.sub(1, yc), tf.log(tf.sub(1, yc)))));
  return tf.relu(tf.sub(ce, h));   // = KL(y‖p) ≥ 0, 기울기는 일반 BCE와 동일
}
export function lossParts(pred, y, steerW, mode = 'mse') {
  const outDim = pred.shape[1];
  const B = pred.shape[0];
  const pc = outDim > AI_CTRL_N ? pred.slice([0, 0], [B, AI_CTRL_N]) : pred;
  const yc = outDim > AI_CTRL_N ? y.slice([0, 0], [B, AI_CTRL_N]) : y;
  let ctrl;
  if (mode === 'accel') {
    // 종방향 = 원하는 가속도: 페달 [가속, 제동] → 순 가속 요구량(m/s², 주행 저항 포함)으로 환원해 비교.
    // 가속 페달 단위(÷maxAccel)로 정규화 → 제동 쪽 오차는 maxBrake/maxAccel배 크게 반영 (안전 측)
    const V = CONFIG.vehicle;
    const need = (t) => tf.sub(tf.mul(t.slice([0, 1], [B, 1]), V.maxAccel), tf.mul(t.slice([0, 2], [B, 1]), V.maxBrake));
    const steer = tf.square(tf.sub(pc.slice([0, 0], [B, 1]), yc.slice([0, 0], [B, 1]))).reshape([B]).mul(steerW);
    const yb = yc.slice([0, 2], [B, 1]);
    const bw = tf.add(1, tf.mul(tf.cast(tf.greater(yb, 0.05), 'float32'), CONFIG.train.brakePosWeight)).reshape([B]);
    const acc = tf.square(tf.sub(need(pc), need(yc)).div(V.maxAccel)).reshape([B]).mul(bw).mul(2);
    ctrl = tf.add(steer, acc).div(steerW + 2);
  } else if (mode === 'bce') {
    const steer = tf.square(tf.sub(pc.slice([0, 0], [B, 1]), yc.slice([0, 0], [B, 1]))).reshape([B]).mul(steerW);
    const thr = softBCE(pc.slice([0, 1], [B, 1]), yc.slice([0, 1], [B, 1])).reshape([B]);
    const yb = yc.slice([0, 2], [B, 1]);
    const bw = tf.add(1, tf.mul(tf.cast(tf.greater(yb, 0.05), 'float32'), CONFIG.train.brakePosWeight)).reshape([B]);
    const brk = softBCE(pc.slice([0, 2], [B, 1]), yb).reshape([B]).mul(bw);
    ctrl = tf.add(tf.add(steer, thr), brk).div(steerW + 2);
  } else {
    const cw = tf.tensor1d([steerW, 1, 1]);
    ctrl = tf.sum(tf.mul(tf.square(tf.sub(pc, yc)), cw), 1).div(steerW + 2);
  }
  const pedal = tf.mul(pc.slice([0, 1], [B, 1]), pc.slice([0, 2], [B, 1])).reshape([B]);
  if (outDim === AI_CTRL_N) return { ctrl, pedal, aux: null };
  const pr = pred.slice([0, AI_CTRL_N], [B, AI_AUX_REG_N]), yr = y.slice([0, AI_CTRL_N], [B, AI_AUX_REG_N]);
  const pl = pred.slice([0, AI_CTRL_N + AI_AUX_REG_N], [B, AI_LIGHT_N]), yl = y.slice([0, AI_CTRL_N + AI_AUX_REG_N], [B, AI_LIGHT_N]);
  const reg = tf.mean(tf.square(tf.sub(pr, yr)), 1);
  // 신호 분류: 클래스 가중 교차 엔트로피 (정답 클래스의 가중치를 곱함 → 드문 황색 신호가 묻히지 않게)
  const lw = tf.sum(tf.mul(yl, tf.tensor1d(CONFIG.train.lightClassWeights || [1, 1, 1, 1])), 1);
  const ce = tf.neg(tf.sum(tf.mul(yl, tf.log(tf.clipByValue(pl, 1e-7, 1))), 1)).mul(lw);
  // 미래 조향 [0.4초, 0.8초 뒤]: 조향과 같은 척도의 MSE
  let fut = null;
  if (outDim >= AI_FUT_IDX + AI_FUT_N && y.shape[1] >= AI_FUT_IDX + AI_FUT_N) {
    fut = tf.mean(tf.square(tf.sub(pred.slice([0, AI_FUT_IDX], [B, AI_FUT_N]), y.slice([0, AI_FUT_IDX], [B, AI_FUT_N]))), 1).mul(steerW / (steerW + 2));
  }
  return { ctrl, pedal, aux: tf.add(reg, tf.mul(ce, 0.5)), fut };
}
// 학습 손실: 제어 + aux 가중치 × 보조 + 페달 페널티 (AI만), 샘플 가중치(사고/교정 데이터 우선) 적용
// 손실 방식: 가속도 출력 모델 → 'accel', 페달 출력 모델 → 설정(pedalLoss), NPC 모델은 기존 MSE 유지
export function lossModeFor(model, kind) { return kind !== 'ai' ? 'mse' : hasAccelHead(model) ? 'accel' : CONFIG.train.pedalLoss; }
function weightedLoss(pred, y, w, steerW, kind, mode = 'mse') {
  const { ctrl, pedal, aux, fut } = lossParts(pred, y, steerW, mode);
  let per = ctrl;
  if (kind === 'ai') {
    if (aux) per = tf.add(per, tf.mul(aux, CONFIG.train.auxLossWeight));
    if (fut) per = tf.add(per, tf.mul(fut, CONFIG.train.futureSteerWeight));
    per = tf.add(per, tf.mul(pedal, CONFIG.train.pedalConflictWeight));
  }
  const wn = w ? tf.div(w, tf.mean(w).add(1e-6)) : null;
  return wn ? tf.mean(tf.mul(per, wn)) : tf.mean(per);
}

// 행동 복제의 '관성 문제' 완화: 정지 대기 프레임(속도≈0, 제동)은 낮추고 출발 프레임은 높인다
export function balanceWeights(buf, B) {
  for (let b = 0; b < B; b++) {
    const speed = buf.vec[b * VEC_N + SPEED_IDX];      // 현재 프레임 정규화 속도
    const od = buf.y.length / buf.w.length;             // 출력 차원 (앞 3개가 제어)
    const thr = buf.y[b * od + 1], brk = buf.y[b * od + 2];
    if (speed < 0.03 && brk > 0.2) buf.w[b] *= 0.3;
    else if (speed < 0.25 && thr > 0.2) buf.w[b] *= 3.0;
  }
}

function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = rng.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; }

// 검증: 전체 손실 + 제어 손실(구버전과 비교 가능) + 보조 헤드 지표(신호 정확도, 차선 오차 MAE, TTC MAE)
export async function evaluateLoss(model, kind, dataset, indices, steerW, opts = {}) {
  if (!indices.length) return { total: NaN };
  const max = opts.maxSamples ?? CONFIG.train.valMaxSamples;
  const idx = indices.length > max ? shuffle(indices.slice()).slice(0, max) : indices;
  const B = Math.min(128, Math.max(32, CONFIG.train.batchSize * 4)), od = dataset.outDim;   // 모바일(배치 16)은 64로 메모리 절약
  const buf = makeBuffers(dataset, B);
  const acc = { futSE: 0, futN: 0, total: 0, ctrl: 0, lightOk: 0, lightN: 0, laneAE: 0, ttcAE: 0, n: 0, steerSE: 0, brakeSE: 0, thrSE: 0, aSE: 0, aY: 0, aY2: 0, bP: 0, bP2: 0, bY: 0, bY2: 0, conf: Array.from({ length: AI_LIGHT_N }, () => new Array(AI_LIGHT_N).fill(0)) };
  for (let i = 0; i < idx.length; i += B) {
    const part = idx.slice(i, i + B), n = part.length;
    dataset.fillBatch(part, buf, 0);
    if (opts.perturb) opts.perturb(buf, n);                       // 실험: 특징 순열 등
    const t = tf.tidy(() => {
      const xs = toInputs(kind, buf, n, model);
      const pred = model.apply(kind === 'ai' ? xs : xs[0], { training: false });
      const y = tf.tensor2d(buf.y.subarray(0, n * od), [n, od]);
      const out = [weightedLoss(pred, y, null, steerW, kind, lossModeFor(model, kind)), tf.mean(lossParts(pred, y, steerW).ctrl)];
      if (od > AI_CTRL_N) out.push(pred);
      return out;
    });
    const [lt, ct, pt] = t;
    acc.total += (await lt.data())[0] * n; acc.ctrl += (await ct.data())[0] * n; acc.n += n;
    if (pt) {
      const p = await pt.data();
      for (let b = 0; b < n; b++) {
        const o = b * od, L0 = AI_CTRL_N + AI_AUX_REG_N;
        let pm = 0, ym = 0;
        for (let k = 1; k < AI_LIGHT_N; k++) { if (p[o + L0 + k] > p[o + L0 + pm]) pm = k; if (buf.y[o + L0 + k] > buf.y[o + L0 + ym]) ym = k; }
        acc.lightOk += pm === ym ? 1 : 0; acc.lightN++; acc.conf[ym][pm]++;
        acc.steerSE += (p[o] - buf.y[o]) ** 2; acc.brakeSE += (p[o + 2] - buf.y[o + 2]) ** 2; acc.thrSE += (p[o + 1] - buf.y[o + 1]) ** 2;
        { const V = CONFIG.vehicle, ap = p[o + 1] * V.maxAccel - p[o + 2] * V.maxBrake, ay = buf.y[o + 1] * V.maxAccel - buf.y[o + 2] * V.maxBrake; acc.aSE += (ap - ay) ** 2; acc.aY += ay; acc.aY2 += ay * ay; }
        if (od >= AI_FUT_IDX + AI_FUT_N) { acc.futSE += (p[o + AI_FUT_IDX] - buf.y[o + AI_FUT_IDX]) ** 2; acc.futN++; }
        acc.bP += p[o + 2]; acc.bP2 += p[o + 2] ** 2; acc.bY += buf.y[o + 2]; acc.bY2 += buf.y[o + 2] ** 2;
        acc.laneAE += Math.abs(p[o + 3] - buf.y[o + 3]) * 1.5 * CONFIG.road.laneWidth * 0.5;   // m 단위로 환산
        acc.ttcAE += Math.abs(p[o + 5] - buf.y[o + 5]);
      }
    }
    t.forEach((x) => x.dispose());
    await tf.nextFrame();
  }
  return {
    total: acc.total / acc.n, ctrl: acc.ctrl / acc.n,
    lightAcc: acc.lightN ? acc.lightOk / acc.lightN : null,
    laneMAE: acc.lightN ? acc.laneAE / acc.lightN : null, ttcMAE: acc.lightN ? acc.ttcAE / acc.lightN : null,
    steerMSE: acc.lightN ? acc.steerSE / acc.lightN : null, brakeMSE: acc.lightN ? acc.brakeSE / acc.lightN : null,
    lightConf: acc.lightN ? acc.conf : null,   // [정답][예측]
    throttleMSE: acc.lightN ? acc.thrSE / acc.lightN : null,
    futSteerMSE: acc.futN ? acc.futSE / acc.futN : null,           // 0.4초 뒤 조향 예측 오차
    // 순 가속 요구량(m/s²) 오차와 설명력 R² (0 = 평균만 맞히는 수준, 1 = 완벽)
    accelRMSE: acc.lightN ? Math.sqrt(acc.aSE / acc.lightN) : null,
    accelR2: acc.lightN ? 1 - (acc.aSE / acc.lightN) / Math.max(1e-9, acc.aY2 / acc.lightN - (acc.aY / acc.lightN) ** 2) : null,
    // 제동 출력/정답의 표준편차: 출력 편차가 0에 가까우면 입력과 무관한 상수 출력(제동 헤드 붕괴)
    brakePredStd: acc.lightN ? Math.sqrt(Math.max(0, acc.bP2 / acc.lightN - (acc.bP / acc.lightN) ** 2)) : null,
    brakeLabelStd: acc.lightN ? Math.sqrt(Math.max(0, acc.bY2 / acc.lightN - (acc.bY / acc.lightN) ** 2)) : null,
    brakePredMean: acc.lightN ? acc.bP / acc.lightN : null, brakeLabelMean: acc.lightN ? acc.bY / acc.lightN : null,
  };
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
  const lmode = lossModeFor(opts.model, kind);
  const optimizer = tf.train.adam(opts.lr ?? CONFIG.train.learningRate);
  const vars = model.trainableWeights.map((w) => w.read());
  const split = dataset.splitIndices();
  const trainIdx = kind === 'ai' && dataset.withoutDart ? dataset.withoutDart(split.train) : split.train;
  const valIdx = kind === 'ai' && dataset.withoutDart ? dataset.withoutDart(split.val) : split.val;
  if (trainIdx.length < B) { optimizer.dispose(); throw new Error(`학습 데이터 부족 (${trainIdx.length}개). 최소 ${B}개 이상 필요`); }
  const buf = makeBuffers(dataset, B);
  const aug = kind === 'ai' ? { brightness: CONFIG.train.augmentBrightness, contrast: CONFIG.train.augmentContrast || 0 } : 0;
  const rNoise = kind === 'ai' ? CONFIG.train.rangingNoise || 0 : 0;
  // 최적 검증 체크포인트: 에포크마다 같은 검증 부분집합으로 비교 (무작위 부분집합이면 선택이 잡음에 좌우됨)
  const useBest = !opts.skipVal && epochs > 1 && CONFIG.train.bestCheckpoint && valIdx.length > 0;
  const valMax = CONFIG.train.valMaxSamples;
  let valSub = valIdx;
  if (valIdx.length > valMax) {
    let sd = 1234567; const r01 = () => ((sd = (sd * 1103515245 + 12345) >>> 0) / 4294967296);
    valSub = valIdx.slice(); for (let i = valSub.length - 1; i > 0; i--) { const j = Math.floor(r01() * (i + 1)); [valSub[i], valSub[j]] = [valSub[j], valSub[i]]; }
    valSub = valSub.slice(0, valMax);
  }
  let best = { val: Infinity, epoch: 0, weights: null };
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
      dataset.fillBatch(part, buf, aug);
      if (rNoise) {   // LiDAR/Radar 입력(3프레임 모두)에 미세 가우시안 노이즈
        for (let b2 = 0; b2 < B; b2++) { const o = b2 * VEC_N; for (let q = 0; q < RANGING_IN; q++) buf.vec[o + q] += rng.gauss() * rNoise; }
      }
      if (kind === 'ai') balanceWeights(buf, B);
      const lossT = tf.tidy(() => {
        const xs = toInputs(kind, buf, B, model);
        const y = tf.tensor2d(buf.y, [B, dataset.outDim]);
        const w = tf.tensor1d(buf.w);
        return optimizer.minimize(() => {
          const pred = model.apply(kind === 'ai' ? xs : xs[0], { training: true });
          return weightedLoss(pred, y, w, steerW, kind, lmode);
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
    const ev = opts.skipVal ? { total: NaN } : await evaluateLoss(model, kind, dataset, valSub, steerW);
    if (useBest && ev.total < best.val) {
      // 새 최저 검증 손실 → 가중치 백업 (이전 백업은 해제)
      if (best.weights) best.weights.forEach((w) => w.dispose());
      best = { val: ev.total, epoch: ep + 1, weights: model.getWeights().map((w) => w.clone()) };
    }
    const rec = { epoch: ep + 1, train: sum / cnt, val: ev.total, nTrain: trainIdx.length, nVal: valIdx.length };
    if (ev.ctrl !== undefined) rec.valCtrl = ev.ctrl;
    if (ev.lightAcc !== undefined && ev.lightAcc !== null) Object.assign(rec, { lightAcc: ev.lightAcc, laneMAE: ev.laneMAE, ttcMAE: ev.ttcMAE });
    history.push(rec);
    if (opts.onEpoch) opts.onEpoch(rec);
  }
  optimizer.dispose();
  let restored = null;
  if (best.weights) {
    if (history.length && best.epoch !== history[history.length - 1].epoch) { model.setWeights(best.weights); restored = best.epoch; }
    best.weights.forEach((w) => w.dispose());
  }
  return { history, stopped, nTrain: trainIdx.length, nVal: valIdx.length, bestEpoch: best.epoch || null, restored };
}
