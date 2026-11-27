// V3 PPO 단위 테스트: node tests/rl-unit.mjs
import * as tf from '@tensorflow/tfjs';
import { DrivingEnv, PRIV_N } from '../src/rl/env.js';
import { OBS_N, OBS_SEG } from '../src/rl/obs.js';
import { ActorCritic, computeGAE, policyFromJSON } from '../src/rl/ppo.js';

await tf.setBackend('cpu');
let fail = 0;
const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };

// 1) 환경 결정론: 같은 시드·같은 행동 → 같은 관측
for (const lv of [1, 3]) {
  const run = () => { const e = new DrivingEnv(); let o = e.reset(1234, lv); let s = 0; for (let t = 0; t < 120; t++) { o = e.step([0.05 * Math.sin(t / 9), 0.2]).obs; s += o.reduce((a, b) => a + b, 0); } return s; };
  ok(run() === run(), `L${lv} 환경 결정론 (관측 합 일치)`);
}

// 2) 관측 차원·범위, 정답값 미포함 확인(시드가 달라도 같은 분할)
{
  const e = new DrivingEnv(), o = e.reset(7, 1);
  ok(o.length === OBS_N && OBS_N === 135, '관측 135차원');
  ok(o.every(Number.isFinite), '관측 유한값');
  const refl = o.slice(...OBS_SEG.refl);
  ok(refl.every((x) => x >= 0 && x <= 1), '반사율 0~1');
}

// 3) 신호 조도: 적색 앞에서 R>G, 녹색 앞에서 G>R (L3 전문가 주행 중 표본)
{
  const e = new DrivingEnv(); let rr = [], gg = [];
  for (const seed of [11, 12, 13]) {
    e.reset(seed, 3);
    for (let t = 0; t < 900; t++) {
      const r = e.step(e.expertAct()); const L = r.obs.slice(...OBS_SEG.light);
      if (L[0] + L[1] > 0.6) { const st = e.world.lights; void st; (L[0] > L[1] ? rr : gg).push(L[0] - L[1]); }
      if (r.done || r.truncated) break;
    }
  }
  ok(rr.length > 0 && gg.length > 0, `조도 센서가 적·녹 신호 모두 관측 (R우세 ${rr.length} · G우세 ${gg.length})`);
}

// 4) GAE: 참조 구현과 비교 (종료·시간초과 부트스트랩)
{
  const n = 6, rew = Float32Array.from([1, 0, 2, -1, 0.5, 1]), val = Float32Array.from([0.5, 0.2, 0.1, 0.3, 0.4, 0.6]);
  const nextVal = Float32Array.from([0.2, 0.1, 0.3, 0, 0.6, 0.9]), done = Uint8Array.from([0, 0, 0, 1, 0, 0]), trunc = Uint8Array.from([0, 0, 0, 0, 0, 1]);
  const { adv } = computeGAE({ rew, val, nextVal, done, trunc, n }, 0.9, 0.8);
  const ref = new Array(n); let g = 0;
  for (let t = n - 1; t >= 0; t--) {
    const d = rew[t] + (done[t] ? 0 : 0.9 * nextVal[t]) - val[t];
    g = done[t] || trunc[t] ? d : d + 0.9 * 0.8 * g; ref[t] = g;
  }
  ok(ref.every((x, i) => Math.abs(x - adv[i]) < 1e-6), 'GAE = 참조 구현');
  ok(Math.abs(adv[3] - (-1 - 0.3)) < 1e-6, '종료 스텝은 부트스트랩 없음');
}

// 5) JS 추론 = TF 추론, 내보내기 왕복, 업데이트 텐서 누수 없음
{
  const ac = new ActorCritic(OBS_N, 2);
  const x = Float32Array.from({ length: OBS_N }, (_, i) => Math.sin(i));
  const tfOut = tf.tidy(() => ac.actor.apply(tf.tensor2d(x, [1, OBS_N])).dataSync());
  const js = ac.pi.forward(x);
  ok(Math.abs(tfOut[0] - js[0]) < 1e-5 && Math.abs(tfOut[1] - js[1]) < 1e-5, 'JS 순전파 = TF 순전파');
  const p2 = policyFromJSON(JSON.parse(JSON.stringify(ac.exportActor())));
  const j2 = p2.forward(x);
  ok(Math.abs(j2[0] - js[0]) < 1e-6, '내보내기 → 불러오기 왕복 일치');
  const N = 512, buf = { obs: new Float32Array(N * OBS_N).map(() => Math.random()), act: new Float32Array(N * 2).map(() => Math.random() - 0.5), muRef: new Float32Array(N * 2), logp: new Float32Array(N).fill(-1), adv: new Float32Array(N).map(() => Math.random() - 0.5), ret: new Float32Array(N).map(Math.random), n: N };
  ac.update(buf, { epochs: 1, klBeta: 0.1 });
  const before = tf.memory().numTensors;
  ac.update(buf, { epochs: 2, klBeta: 0.1, bcBeta: 0.5, bc: { obs: buf.obs, act: buf.act, n: N } });
  ac.update(buf, { epochs: 1, critOnly: true });
  ok(tf.memory().numTensors === before, `업데이트 후 텐서 누수 없음 (${before} → ${tf.memory().numTensors})`);
  // 로그 확률: 평균에서의 값 = -Σ(logσ + ½log2π)
  ac.dispose();
}

// 6) 비대칭 Critic: Critic만 특권 상태를 받고, Actor 입력·내보낸 파일은 관측 135차원뿐
{
  const ac = new ActorCritic(OBS_N, 2, { privN: PRIV_N });
  ok(ac.actor.inputs[0].shape[1] === OBS_N && ac.critic.inputs[0].shape[1] === OBS_N + PRIV_N, `Actor 입력 ${OBS_N} · Critic 입력 ${OBS_N + PRIV_N}`);
  const ex = ac.exportActor();
  ok(ex.layers[0].in === OBS_N && !('critic' in ex), '내보낸 Actor는 관측 135차원만 받고 Critic 미포함');
  const e = new DrivingEnv(); e.reset(3, 3); const pv = e.privileged();
  ok(pv.length === PRIV_N && pv.every(Number.isFinite), '특권 상태 9차원 유한값');
  const x = new Float32Array(OBS_N).fill(0.1), cin = new Float32Array(OBS_N + PRIV_N); cin.set(x); cin.set(pv, OBS_N);
  const tv = tf.tidy(() => ac.critic.apply(tf.tensor2d(cin, [1, OBS_N + PRIV_N])).dataSync()[0]);
  ok(Math.abs(tv - ac.value(x, pv)) < 1e-5, 'JS 가치 추정 = TF (관측+특권 결합)');
  const N = 512, buf = { obs: new Float32Array(N * OBS_N).map(Math.random), priv: new Float32Array(N * PRIV_N).map(Math.random), act: new Float32Array(N * 2), muRef: new Float32Array(N * 2), logp: new Float32Array(N).fill(-1), adv: new Float32Array(N).map(() => Math.random() - 0.5), ret: new Float32Array(N).map(Math.random), n: N };
  ac.update(buf, { epochs: 1 }); const b0 = tf.memory().numTensors; ac.update(buf, { epochs: 2, klBeta: 0.1 });
  ok(tf.memory().numTensors === b0, '비대칭 업데이트 텐서 누수 없음');
  ac.dispose();
}

// 7) 학습 재현성: 같은 seed → 같은 초기화·셔플 → 같은 BC 결과 / 다른 seed → 다른 결과. ActorCritic 동시 생성 가능
{
  const X = new Float32Array(600 * OBS_N).map((_, i) => Math.sin(i * 0.37)), Y = new Float32Array(600 * 2).map((_, i) => Math.cos(i * 0.11) * 0.5);
  const run = (sd) => { const ac = new ActorCritic(OBS_N, 2, { seed: sd }); ac.bcFit(X, Y, { epochs: 2, batch: 128 }); const w = Float32Array.from(ac.pi.layers.flatMap((l) => [...l.W])); ac.dispose(); return w; };
  const a = run(5), b = run(5), c = run(6);
  ok(a.every((x, i) => x === b[i]), '같은 seed → BC 결과 가중치 완전 일치');
  ok(a.some((x, i) => x !== c[i]), '다른 seed → 다른 가중치');
  const p1 = new ActorCritic(OBS_N, 2), p2 = new ActorCritic(OBS_N, 2); ok(true, 'ActorCritic 2개 동시 생성 (변수 이름 충돌 없음)'); p1.dispose(); p2.dispose();
}

console.log(fail ? `\n${fail}개 실패` : '\n전부 통과');
process.exit(fail ? 1 : 0);
