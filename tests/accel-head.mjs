// 종방향 "원하는 가속도" 출력 검증
//  1) 고정 페달 변환 층 = 전문가 accelToPedals와 같은 결과   2) 역변환 pedalsToAccel 일치
//  3) 저장/불러오기 후 출력 동일 (사용자 정의 층 직렬화)       4) 가속도 손실의 기울기가 가속 헤드까지 전달
import * as tf from '@tensorflow/tfjs';
import { accelToPedals } from '../src/agents/expert.js';
import { createAIModel, AccelToPedals, pedalsToAccel, ACCEL_SCALE, hasAccelHead, AI_OUT_N } from '../src/ml/models.js';
import { lossParts, lossModeFor } from '../src/ml/trainer.js';
import { IMG_W, IMG_H, RANGING_IN, STATE_IN, TELE_W, TELE_H } from '../src/sensors/sensorSuite.js';
import { CONFIG } from '../src/config.js';
await tf.setBackend('cpu');
let ok = true;
const check = (c, m) => { console.log(`  [${c ? '통과' : '실패'}] ${m}`); ok = ok && c; };
// 1) 변환 층 vs 전문가 함수
const layer = new AccelToPedals();
let maxErr = 0, inv = 0;
for (const v of [0, 0.03, 2, 6, 11.5, 15]) for (const a of [-7, -3, -0.5, 0, 0.2, 1, 2, 3]) {
  const ref = accelToPedals(a, v);
  const st = tf.zeros([1, STATE_IN]).bufferSync(); st.set(v / CONFIG.vehicle.maxSpeed, 0, 0);
  const out = layer.apply([tf.tensor2d([[a / ACCEL_SCALE]]), st.toTensor()]).dataSync();
  maxErr = Math.max(maxErr, Math.abs(out[0] - ref.throttle), Math.abs(out[1] - ref.brake));
  // 역변환: 페달이 포화되지 않은 구간에서 원래 가속도 복원
  if (ref.throttle < 1 && ref.brake < 1 && (ref.throttle > 0 || ref.brake > 0)) inv = Math.max(inv, Math.abs(pedalsToAccel(ref.throttle, ref.brake, v) * ACCEL_SCALE - a));
}
check(maxErr < 1e-5, `고정 페달 변환 = 전문가 accelToPedals (최대 오차 ${maxErr.toExponential(1)})`);
check(inv < 1e-4, `역변환 pedalsToAccel 일치 (최대 오차 ${inv.toExponential(1)} m/s²)`);
// 2) 모델 구조·저장/불러오기
CONFIG.train.longitudinal = 'accel';   // 기본값은 'pedals' — 이 테스트는 가속도 헤드 구조를 검증
const m = createAIModel();
check(hasAccelHead(m) && m.outputs[0].shape[1] === AI_OUT_N && lossModeFor(m, 'ai') === 'accel', `가속도 헤드 모델 (출력 ${m.outputs[0].shape[1]}차원, 손실 '${lossModeFor(m, 'ai')}')`);
const xs = [tf.randomUniform([4, IMG_H, IMG_W, 3]), tf.randomUniform([4, RANGING_IN]), tf.randomUniform([4, STATE_IN]), tf.randomUniform([4, TELE_H, TELE_W, 3])];
const y0 = m.predict(xs).dataSync();
let saved; await m.save(tf.io.withSaveHandler(async (a) => { saved = a; return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } }; }));
const m2 = await tf.loadLayersModel(tf.io.fromMemory(saved));
const y1 = m2.predict(xs).dataSync();
let d = 0; for (let i = 0; i < y0.length; i++) d = Math.max(d, Math.abs(y0[i] - y1[i]));
check(hasAccelHead(m2) && d < 1e-6, `저장 → 불러오기 후 출력 동일 (차이 ${d.toExponential(1)})`);
// 3) 기울기: 가속 헤드 가중치까지 전달되고, 정지(v=0)·감속 정답에서도 0이 아님
const y = tf.tensor2d(Array.from({ length: 4 }, (_, i) => [0, i % 2 ? 0.4 : 0, i % 2 ? 0 : 0.5, 0, 0, 0, 1, 0, 0, 0]));
const head = m.getLayer('long_accel').trainableWeights[0];
const g = tf.variableGrads(() => tf.mean(lossParts(m.apply(xs), y, 2, 'accel').ctrl), [head.read()]);
const gn = Object.values(g.grads)[0].abs().sum().dataSync()[0];
check(gn > 1e-6, `가속도 손실 기울기가 가속 헤드까지 전달 (|∇| ${gn.toExponential(2)})`);
console.log(ok ? '가속도 출력 검증 통과' : '가속도 출력 검증 실패'); process.exit(ok ? 0 : 1);
