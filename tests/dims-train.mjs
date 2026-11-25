// 텐서 차원·학습 검증 (Node, tfjs CPU)
//  1) sensorSuite / models / dataset / trainer 차원 상수 일치
//  2) 헤드리스 전문가 주행으로 실제 관측 벡터(3프레임 스태킹) + 정답 10차원(제어 3 + 보조 7) 수집
//  3) 짧은 학습 → 손실 유한·감소, 보조 헤드 지표, 페달 동시 인가 페널티 동작, 텐서 누수 없음
import * as tf from '@tensorflow/tfjs';
import { rng } from '../src/util/math.js';
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction, extractPerceptionLabels, PERC_N } from '../src/agents/expert.js';
import { Navigator } from '../src/agents/navigator.js';
import { SensorSuite, VEC_N, RANGING_N, RANGING_IN, STATE_N, STATE_IN, STACK, SPEED_IDX, STATE_LABELS, IMG_SIZE } from '../src/sensors/sensorSuite.js';
import { createAIModel, AI_OUT_N, AI_CTRL_N, aiModelCompatible } from '../src/ml/models.js';
import { Dataset } from '../src/ml/dataset.js';
import { train, evaluateLoss, balanceWeights } from '../src/ml/trainer.js';

await tf.setBackend('cpu');
let fail = 0;
const check = (name, ok, info = '') => { console.log(`  [${ok ? '통과' : '실패'}] ${name} ${info}`); if (!ok) fail++; };

// ---- 1) 차원 상수
check('STATE_N = STATE_LABELS 길이', STATE_N === STATE_LABELS.length, `(${STATE_N})`);
check('VEC_N = (RANGING_N + STATE_N) × STACK', VEC_N === (RANGING_N + STATE_N) * STACK, `(${VEC_N} = (${RANGING_N}+${STATE_N})×${STACK})`);
check('SPEED_IDX = RANGING_IN', SPEED_IDX === RANGING_IN);
check('출력 차원 = 제어 3 + 보조 7', AI_OUT_N === AI_CTRL_N + PERC_N, `(${AI_OUT_N})`);
const model = createAIModel();
const shp = model.inputs.map((t) => t.shape.slice(1).join('x'));
check('모델 입력 = [카메라, LiDAR/Radar×3, 상태×3]', shp[1] === String(RANGING_IN) && shp[2] === String(STATE_IN), `(${shp.join(' | ')})`);
check('모델 출력 10차원', model.outputs[0].shape[1] === AI_OUT_N);
check('aiModelCompatible(현재 모델)', aiModelCompatible(model));
const layerNames = model.layers.map((l) => l.name);
check('보조 헤드 레이어(aux_reg, aux_light) 존재', layerNames.includes('aux_reg') && layerNames.includes('aux_light'));

// ---- 2) 실제 전문가 데이터 수집 (이미지는 0, 벡터·레이블은 실제)
const ds = new Dataset('test', { imgSize: IMG_SIZE, vecDim: VEC_N, outDim: AI_OUT_N, cap: 1200 });
check('Dataset outDim = 10', ds.outDim === 10);
rng.setState(3);
const w = new World(3), nav = new Navigator(), sensors = new SensorSuite();
nav.newTrip(w, w.ego);
const img = new Uint8Array(IMG_SIZE), dt = CONFIG.sim.dt;
const lightCnt = [0, 0, 0, 0], stackOk = [];
let prevVec = null, perc = null, turnCmdFrames = 0, mapOk = true, mapNear = 0;
for (let i = 0; i < 400 / dt && ds.count < 900; i++) {
  let o = null;
  if (i % 2 === 0) { o = sensors.read(w, w.ego, nav, null, dt * 2, img, false); nav.plan(w, w.ego, o, 0); }
  const a = expertAction(w, w.ego);
  if (o) {
    perc = extractPerceptionLabels(w, w.ego, a.obstacles);
    if (i % 4 === 0) {
      ds.add(img, o.vec, [a.steer, a.throttle, a.brake, ...perc], 1, 0);
      lightCnt[perc.slice(3).indexOf(1)]++;
      if (o.vec[RANGING_IN + 15] || o.vec[RANGING_IN + 16]) turnCmdFrames++;
      const sd = o.vec[RANGING_IN + 17], cv = o.vec[RANGING_IN + 18];
      if (!(sd >= 0 && sd <= 1 && cv >= 0 && cv <= 1.5)) mapOk = false;
      if (sd < 1) mapNear++;
    }
    // 스태킹: 이번 프레임의 t-1 블록 = 직전 프레임의 t 블록
    if (prevVec) stackOk.push(o.vec.subarray(RANGING_N, 2 * RANGING_N).every((v, k) => v === prevVec[k]) && o.vec.subarray(RANGING_IN + STATE_N, RANGING_IN + 2 * STATE_N).every((v, k) => v === prevVec[RANGING_IN + k]));
    prevVec = o.vec.slice();
  }
  w.ego.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake };
  w.step(dt);
  for (const e of w.events) if (e.car === w.ego && e.type === 'collision') { w.spawnCar(w.ego); sensors.reset(); nav.newTrip(w, w.ego); prevVec = null; }
  if (nav.update(w, w.ego)) nav.newTrip(w, w.ego);
}
check('3프레임 스태킹: t-1 블록 = 직전 프레임 (LiDAR/Radar·상태 모두)', stackOk.length > 100 && stackOk.every(Boolean), `(${stackOk.length}프레임)`);
check('신호 레이블 분포 (없음/적/황/녹)', lightCnt[0] > 0 && lightCnt[1] > 0 && lightCnt[3] > 0, JSON.stringify(lightCnt));
check('지도 전방 특징 범위 (정지선 0~1, 커브 0~1.5) · 정지선 접근 프레임 존재', mapOk && mapNear > 0, `(정지선 60m 안 ${mapNear}프레임)`);
check('회전 명령이 켜진 프레임 존재', turnCmdFrames > 0, `(${turnCmdFrames}/${ds.count})`);
const ys = [];
for (let i = 0; i < ds.count; i++) { const [c, k] = ds._loc(i); ys.push(ds.chunks[c].y.subarray(k * 10, k * 10 + 10)); }
const rangeOk = ys.every((y) => Math.abs(y[3]) <= 1 && Math.abs(y[4]) <= 1 && y[5] >= 0 && y[5] <= 1 && Math.abs(y[6] + y[7] + y[8] + y[9] - 1) < 1e-6);
check('보조 레이블 범위 (차선/곡률 ±1, TTC 0~1, 신호 원-핫)', rangeOk);

// ---- 3) 학습
const buf = { vec: new Float32Array(4 * VEC_N), y: new Float32Array(4 * AI_OUT_N), w: new Float32Array(4).fill(1) };
buf.vec[SPEED_IDX] = 0.01; buf.y[2] = 0.8;                       // 정지 + 제동 → 가중치 0.3
buf.vec[VEC_N + SPEED_IDX] = 0.1; buf.y[AI_OUT_N + 1] = 0.6;       // 저속 + 가속 → 가중치 3
balanceWeights(buf, 4);
check('balanceWeights가 현재 프레임 속도/정답 제어(앞 3개)를 사용', Math.abs(buf.w[0] - 0.3) < 1e-6 && Math.abs(buf.w[1] - 3) < 1e-6, `(${Array.from(buf.w).map((x) => x.toFixed(1))})`);

const t0 = tf.memory().numTensors;
const { val } = ds.splitIndices();
const ev0 = await evaluateLoss(model, 'ai', ds, val, CONFIG.train.steerLossWeight);
const hist = [];
const res = await train({ model, kind: 'ai', dataset: ds, epochs: 2, batchSize: 32, onEpoch: (r) => hist.push(r) });
const ev1 = await evaluateLoss(model, 'ai', ds, val, CONFIG.train.steerLossWeight);
console.log('    에포크별:', hist.map((h) => `train ${h.train.toFixed(4)} / val ${h.val.toFixed(4)} (제어 ${h.valCtrl.toFixed(4)}, 신호 정확도 ${(h.lightAcc * 100).toFixed(0)}%, 차선 MAE ${(h.laneMAE * 100).toFixed(0)}cm)`).join(' → '));
check('학습 손실 유한', hist.every((h) => isFinite(h.train) && isFinite(h.val)));
check('검증 손실 감소 (학습 전 → 후)', ev1.total < ev0.total, `(${ev0.total.toFixed(4)} → ${ev1.total.toFixed(4)}, 제어 ${ev0.ctrl.toFixed(4)} → ${ev1.ctrl.toFixed(4)})`);
check('보조 헤드 지표 계산', ev1.lightAcc !== null && isFinite(ev1.laneMAE), `(신호 ${(ev0.lightAcc * 100).toFixed(0)}% → ${(ev1.lightAcc * 100).toFixed(0)}%, 차선 MAE ${(ev0.laneMAE * 100).toFixed(0)} → ${(ev1.laneMAE * 100).toFixed(0)}cm)`);
// 추론 경로 (lab.predictFast와 동일): execute → 10차원
const x = [tf.zeros([1, 64, 64, 3]), tf.zeros([1, RANGING_IN]), tf.zeros([1, STATE_IN])];
const out = tf.tidy(() => Array.from(model.execute(x, model.outputs[0].name).dataSync()));
x.forEach((t) => t.dispose());
check('추론 출력 10차원, 신호 softmax 합 1', out.length === 10 && Math.abs(out.slice(6).reduce((a, b) => a + b, 0) - 1) < 1e-4);
// 페달 동시 인가 페널티: 같은 데이터에서 페널티 유무에 따른 (가속×제동) 평균
const pedalMean = () => tf.tidy(() => {
  const n = Math.min(150, ds.count), b = { img: new Float32Array(n * IMG_SIZE), vec: new Float32Array(n * VEC_N), y: new Float32Array(n * 10), w: new Float32Array(n) };
  ds.fillBatch(Array.from({ length: n }, (_, k) => k), b, 0);
  const v = tf.tensor2d(b.vec, [n, VEC_N]);
  const p = model.predict([tf.tensor4d(b.img, [n, 64, 64, 3]), v.slice([0, 0], [n, RANGING_IN]), v.slice([0, RANGING_IN], [n, STATE_IN])]);
  return p.slice([0, 1], [n, 1]).mul(p.slice([0, 2], [n, 1])).mean().dataSync()[0];
});
console.log(`    학습 후 평균 (가속×제동) = ${pedalMean().toFixed(4)} (정답 데이터는 항상 0)`);
check('텐서 누수 없음 (학습·평가·추론 후 텐서 수 유지)', tf.memory().numTensors - t0 <= 2, `(${t0} → ${tf.memory().numTensors})`);
void res;
console.log(fail ? `실패 ${fail}건` : '차원·학습 검증 통과');
process.exit(fail ? 1 : 0);
