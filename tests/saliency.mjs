// Grad-CAM 검증: (1) 레이어 재적용 헤드가 실제 모델 출력과 일치 (2) 맵 범위/크기 (3) 텐서 누수 없음
// (4) 수치 검증: 활성화에 작은 변화를 줬을 때 출력 변화 ≈ 기울기 (유한 차분)
import * as tf from '@tensorflow/tfjs';
import { createAIModel, hasAccelHead } from '../src/ml/models.js';
import { CONFIG } from '../src/config.js';
import { GradCAM } from '../src/ml/saliency.js';
import { RANGING_IN, STATE_IN, TELE_W, TELE_H } from '../src/sensors/sensorSuite.js';
await tf.setBackend('cpu');
let fail = 0; const ok = (n, c, i = '') => { console.log(`  [${c ? '통과' : '실패'}] ${n} ${i}`); if (!c) fail++; };
// 두 종방향 구조 모두 검증: 'pedals'(페달 직접) / 'accel'(원하는 가속도 + 고정 페달 변환, 기본)
for (const longi of ['pedals', 'accel']) {
CONFIG.train.longitudinal = longi;
console.log(`== 종방향 출력: ${longi}`);
const model = createAIModel();
const g = new GradCAM();
// 제동 근거 함수: 페달 모델 = 제동 출력, 가속도 모델 = −가속도 (saliency.js와 같은 정의)
const brakeOf = (Lf, h) => hasAccelHead(model) ? Lf('long_accel').apply(h).neg().sum() : Lf('pedals').apply(h).slice([0, 1], [1, 1]).sum();
const x = [tf.randomUniform([1, 64, 64, 3]), tf.randomUniform([1, RANGING_IN]), tf.randomUniform([1, STATE_IN]), tf.randomUniform([1, TELE_H, TELE_W, 3])];
// 망원 브랜치 특징 (광각 히트맵에서는 상수)
const teleOf = (Lf) => Lf('tele_feat').apply(Lf('tele_flat').apply(Lf('tele_conv2').apply(Lf('tele_conv1').apply(x[3]))));
const real = Array.from(model.predict(x).dataSync()).slice(0, 3);
const n0 = tf.memory().numTensors;
for (const t of ['steer', 'brake', 'light', 'auto']) {
  const r = g.compute(model, x, t, t === 'auto' ? tf.tidy(() => Array.from(model.predict(x).dataSync())) : null);
  const d = Math.max(...r.out.map((v, i) => Math.abs(v - real[i])));
  ok(`대상 ${t}: 재구성 헤드 = 모델 출력`, d < 1e-5, `(최대 차이 ${d.toExponential(1)}, ${r.label})`);
  ok(`대상 ${t}: 맵 ${r.h}×${r.w}, 0~1${r.pos ? ' (양의 기울기 대체)' : ''}`, r.h === 8 && r.w === 8 && r.map.every((v) => v >= 0 && v <= 1 + 1e-6) && Math.max(...r.map) > 0.99);
}
// 표준 Grad-CAM 맵 직접 계산과 비교 (대체가 아닌 경우)
{
  const L2 = (n) => model.getLayer(n);
  const trunk2 = tf.model({ inputs: model.inputs[0], outputs: L2('cam_conv3').output });
  const flat2 = model.layers.find((l) => l.getClassName() === 'Flatten');
  const ref = tf.tidy(() => {
    const a = trunk2.predict(x[0]); const r2 = L2('rng_d2').apply(L2('rng_d1').apply(x[1])), s2 = L2('st_d1').apply(x[2]), t2 = teleOf(L2);
    const fb = (q) => brakeOf(L2, L2('fuse_d2').apply(L2('fuse_d1').apply(L2('fusion').apply([L2('cam_feat').apply(flat2.apply(q)), r2, s2, t2]))));
    const gg = tf.grad(fb)(a); let c = tf.relu(a.mul(gg.mean([1, 2], true)).sum(-1)).reshape([-1]);
    let pos = false;
    if (c.max().dataSync()[0] <= 1e-8) { pos = true; c = a.mul(tf.relu(gg).mean([1, 2], true)).sum(-1).reshape([-1]); }
    const m = c.max(); return { map: c.div(m.add(1e-12)).dataSync(), pos };
  });
  const rb = g.compute(model, x, 'brake');
  const d = Math.max(...Array.from(ref.map).map((v, i) => Math.abs(v - rb.map[i])));
  ok(`제동 맵 = 수식 직접 계산 (${ref.pos ? '양의 기울기 대체 경로' : '표준 Grad-CAM 경로'})`, d < 1e-5 && ref.pos === rb.pos, `(최대 차이 ${d.toExponential(1)})`);
}
ok('텐서 누수 없음', tf.memory().numTensors === n0, `(${n0} → ${tf.memory().numTensors})`);
// 유한 차분: 제동 출력의 a3 기울기 검증 (Grad-CAM 수식의 기반)
const L = (n) => model.getLayer(n);
const trunk = tf.model({ inputs: model.inputs[0], outputs: L('cam_conv3').output });
const a3 = trunk.predict(x[0]);
const r = L('rng_d2').apply(L('rng_d1').apply(x[1])), s = L('st_d1').apply(x[2]), tf0 = teleOf(L);
const flat = model.layers.find((l) => l.getClassName() === 'Flatten');
const f = (a) => brakeOf(L, L('fuse_d2').apply(L('fuse_d1').apply(L('fusion').apply([L('cam_feat').apply(flat.apply(a)), r, s, tf0]))));
const grad = tf.grad(f)(a3).dataSync();
let worst = 0;
for (const idx of [5, 400, 1777, 3000]) {
  const e = 1e-2, buf = a3.dataSync().slice(); buf[idx] += e;
  const num = (f(tf.tensor(buf, a3.shape)).dataSync()[0] - f(a3).dataSync()[0]) / e;
  worst = Math.max(worst, Math.abs(num - grad[idx]));
}
ok('기울기 = 유한 차분 (4개 지점)', worst < 1e-3, `(최대 오차 ${worst.toExponential(1)})`);
[a3, r, s, tf0, ...x].forEach((t) => t.dispose()); model.dispose();
}
CONFIG.train.longitudinal = 'accel';
console.log(fail ? `실패 ${fail}건` : 'Grad-CAM 검증 통과'); process.exit(fail ? 1 : 0);
