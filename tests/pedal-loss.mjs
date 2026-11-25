// 제동 손실 검증: 출력이 0 근처로 쏠린 "죽은 제동 헤드"에서도 BCE는 학습 신호(기울기)가 살아 있는가
//  + 정답과 같으면 손실 0, 제동 정답 프레임 가중치, 가림 설정(차단 입력) 적용 확인
import * as tf from '@tensorflow/tfjs';
import { lossParts } from '../src/ml/trainer.js';
import { setInputAblation, getInputAblation, maskedVec } from '../src/ml/ablation.js';
import { RANGING_IN, STATE_N, STACK, VEC_N } from '../src/sensors/sensorSuite.js';
import { CONFIG } from '../src/config.js';
await tf.setBackend('cpu');
let ok = true;
const check = (c, m) => { console.log(`  [${c ? '통과' : '실패'}] ${m}`); ok = ok && c; };
const logit = (p) => Math.log(p / (1 - p));
// 제동 출력의 로짓 z에 대한 기울기 (sigmoid 뒤 손실): 죽은 헤드 p=0.0001, 정답 제동 1.0
const gradAt = (mode, pBrake, yBrake) => {
  const z = tf.scalar(logit(pBrake));
  const g = tf.grad((zz) => {
    const p = tf.sigmoid(zz).reshape([1, 1]);
    const pred = tf.concat([tf.zeros([1, 1]), tf.fill([1, 1], 0), p, tf.zeros([1, 7])], 1);
    const y = tf.tensor2d([[0, 0, yBrake, 0, 0, 0, 1, 0, 0, 0]]);
    return lossParts(pred, y, 2, mode).ctrl.sum();
  })(z);
  return Math.abs(g.dataSync()[0]);
};
const gM = gradAt('mse', 1e-4, 1), gB = gradAt('bce', 1e-4, 1);
console.log(`  죽은 제동 헤드(p=0.0001, 정답 1)의 로짓 기울기: MSE ${gM.toExponential(2)} / BCE ${gB.toExponential(2)} (${(gB / gM).toFixed(0)}배)`);
check(gB / gM > 1000, 'BCE는 출력이 0에 붙어도 기울기가 사라지지 않음 (MSE 대비 1000배 이상)');
// 정답과 같은 예측이면 손실 ≈ 0 (부드러운 정답 엔트로피를 빼서 최솟값 0)
const same = tf.tidy(() => {
  const y = tf.tensor2d([[0.3, 0.7, 0, 0, 0, 0, 1, 0, 0, 0], [-0.2, 0, 0.6, 0, 0, 0, 0, 1, 0, 0]]);
  return lossParts(y, y, 2, 'bce').ctrl.dataSync();
});
check(Math.max(...same) < 1e-4, `정답 = 예측이면 제어 손실 0 (${Array.from(same).map((v) => v.toExponential(1)).join(', ')})`);
// 제동 정답 프레임 가중치: 같은 오차라도 제동 정답(>0.05) 프레임 손실이 (1+brakePosWeight)배
const [lPos, lNeg] = tf.tidy(() => {
  const mk = (yb, pb) => lossParts(tf.tensor2d([[0, 0, pb, 0, 0, 0, 1, 0, 0, 0]]), tf.tensor2d([[0, 0, yb, 0, 0, 0, 1, 0, 0, 0]]), 2, 'bce').ctrl.dataSync()[0];
  return [mk(0.6, 0.3), mk(0.04, 0.3)];
});
check(lPos > lNeg, `제동 정답 프레임 가중치 적용 (제동 0.6: ${lPos.toFixed(3)} > 제동 0.04: ${lNeg.toFixed(3)}, 가중 ${CONFIG.train.brakePosWeight})`);
// 차단 입력: 기본 설정 accelHist → 상태 블록의 가속도(3번) ×3프레임만 0
setInputAblation(CONFIG.train.blockedInputs);
const v = maskedVec(new Float32Array(VEC_N).fill(1));
const zeros = []; for (let i = 0; i < VEC_N; i++) if (v[i] === 0) zeros.push(i);
const want = Array.from({ length: STACK }, (_, k) => RANGING_IN + k * STATE_N + 3);
check(getInputAblation().join() === 'accelHist' && zeros.join() === want.join(), `기본 차단 입력 accelHist → 인덱스 ${zeros.join(',')} 만 0`);
setInputAblation([]);
check(maskedVec(new Float32Array(VEC_N).fill(1)).every((x) => x === 1), '가림 해제 시 입력 그대로');
console.log(ok ? '제동 손실 검증 통과' : '제동 손실 검증 실패'); process.exit(ok ? 0 : 1);
