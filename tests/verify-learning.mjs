// PPO·DAgger가 실제로 정책을 갱신하고, 학습에 쓰지 않은 도로에서 성능이 바뀌는지 검증
//  1) 약한 BC 정책(전문가 2,000스텝 · 2 epoch)을 만든다
//  2) 같은 출발 가중치에서 (a) PPO N회 업데이트, (b) DAgger R라운드, (c) 대조군(업데이트 0회)
//  3) 각 결과의 가중치 변화량(상대 L2), 고정 탐침 관측 512개의 행동 변화, 블라인드 시드(900000~) 결정론 평가
//  L1·L2 코스는 시드마다 새로 생성되는 도로 → 평가 도로는 학습 도로와 겹치지 않는다(기하 해시로 확인)
// 사용: node tests/verify-learning.mjs [--ppo 20] [--dagger 3] [--eval 30] [--level 1]
import * as tf from '@tensorflow/tfjs';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE } from '../src/rl/ppo.js';
import { getTrack } from '../src/ai/scenarios.js';
import { RNG } from '../src/util/math.js';

await tf.setBackend('cpu');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? Number(process.argv[i + 1]) : d; };
const N_PPO = arg('ppo', 20), N_DAG = arg('dagger', 3), N_EVAL = arg('eval', 30), LV = arg('level', 1);
const rng = new RNG(7), seedTrain = () => 1 + rng.int(800000), log = (...a) => console.log(...a);

// ---- 도로 겹침 검사: 평가 코스와 학습 코스의 기하 해시
const hashTrack = (s) => { const P = getTrack(s, 2, 60).paths[0]; let h = 0; for (let i = 0; i < P.n; i += 37) h = (h * 31 + Math.round(P.x[i] * 10) * 7 + Math.round(P.z[i] * 10)) | 0; return h; };
const evalH = new Set(Array.from({ length: N_EVAL }, (_, i) => hashTrack(900000 + i)));
const trainH = Array.from({ length: 300 }, () => hashTrack(seedTrain()));
log(`도로 겹침: 평가 코스 ${evalH.size}개 고유 · 학습 표본 300개 중 평가와 같은 코스 ${trainH.filter((h) => evalH.has(h)).length}개`);

function evaluate(pi, norm, n = N_EVAL) {
  const env = new DrivingEnv(), nb = new Float32Array(OBS_N); let ok = 0, dist = 0, lane = 0, ln = 0; const rs = {};
  for (let s = 0; s < n; s++) {
    let o = env.reset(900000 + s, LV), r;
    do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
    const m = env.summary(); dist += m.dist; if (m.laneErr !== null) { lane += m.laneErr; ln++; }
    if (r.info.reason) rs[r.info.reason] = (rs[r.info.reason] || 0) + 1; else ok++;
  }
  return { ok, n, dist: Math.round(dist / n), laneCm: ln ? +(lane / ln * 100).toFixed(1) : null, reasons: rs };
}
const flat = (pi) => Float32Array.from(pi.layers.flatMap((l) => [...l.W, ...l.b]));
const relDiff = (a, b) => { let d = 0, n = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; n += a[i] ** 2; } return Math.sqrt(d / n); };
const clone = (pi) => new JSPolicy(pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));

// ---- 1) 약한 BC
const env = new DrivingEnv(), N0 = 2000, obs = new Float32Array(N0 * OBS_N), act = new Float32Array(N0 * ACT_N);
let o = env.reset(seedTrain(), LV);
for (let i = 0; i < N0; i++) { const ea = env.expertAct(); obs.set(o, i * OBS_N); act.set(ea, i * ACT_N); const r = env.step(ea); o = r.obs; if (r.done || r.truncated) o = env.reset(seedTrain(), LV); }
const norm = new ObsNorm(OBS_N); for (let i = 0; i < N0; i++) norm.update(obs.subarray(i * OBS_N, (i + 1) * OBS_N)); norm.freeze();
const nObs = new Float32Array(N0 * OBS_N); for (let i = 0; i < N0; i++) norm.apply(obs.subarray(i * OBS_N, (i + 1) * OBS_N), nObs.subarray(i * OBS_N, (i + 1) * OBS_N));
const mk = () => { const ac = new ActorCritic(OBS_N, ACT_N, { logStd0: -1.6 }); return ac; };
const ac0 = mk(); ac0.bcFit(nObs, act, { epochs: 2 });
const W0 = ac0.actor.getWeights().map((w) => w.clone()), base = clone(ac0.pi), base0 = flat(base);
// 탐침 관측: BC 데이터에서 고정 512개
const probe = Array.from({ length: 512 }, (_, k) => nObs.slice(((k * 37) % N0) * OBS_N, (((k * 37) % N0) + 1) * OBS_N));
const actDiff = (pi) => { let s = 0; for (const x of probe) { const a = base.forward(x), a0 = [a[0], a[1]], b = pi.forward(x); s += Math.abs(b[0] - a0[0]) + Math.abs(b[1] - a0[1]); } return +(s / probe.length / 2).toFixed(4); };
const ev0 = evaluate(base, norm);
log(`출발(약한 BC): 블라인드 L${LV} 완주 ${ev0.ok}/${ev0.n} · ${ev0.dist}m · 차선 ${ev0.laneCm}cm · ${JSON.stringify(ev0.reasons)}`);
const evC = evaluate(clone(base), norm);
log(`대조군(업데이트 0회, 같은 가중치 재평가): 완주 ${evC.ok}/${evC.n} · ${evC.dist}m → 결정론 평가 재현 ${evC.ok === ev0.ok && evC.dist === ev0.dist ? '일치' : '불일치'}`);

// ---- 2a) PPO
{
  const ac = mk(); ac.actor.setWeights(W0); ac.sync();
  const NE = 4, T = 256, N = NE * T, O = OBS_N, A = ACT_N, ref = clone(ac.pi);
  const B = { obs: new Float32Array(N * O), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
  const envs = Array.from({ length: NE }, () => { const e = new DrivingEnv(); e._o = e.reset(seedTrain(), LV); return e; });
  const nb = new Float32Array(O), nb2 = new Float32Array(O);
  for (let u = 0; u < N_PPO; u++) {
    const std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr; let rs = 0;
    envs.forEach((e, k) => { for (let t = 0; t < T; t++) {
      const i = k * T + t; norm.apply(e._o, nb); B.obs.set(nb, i * O);
      const mu = ac.pi.forward(nb), a = [0, 0]; let lp = 0;
      for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
      B.act.set(a, i * A); B.logp[i] = lp; B.muRef.set(ref.forward(nb), i * A); B.val[i] = ac.value(nb);
      const r = e.step(a); B.rew[i] = r.reward; rs += r.reward; B.done[i] = r.done ? 1 : 0; B.trunc[i] = r.truncated || t === T - 1 ? 1 : 0;
      B.nextVal[i] = r.done ? 0 : ac.value(norm.apply(r.obs, nb2));
      e._o = r.done || r.truncated ? e.reset(seedTrain(), LV) : r.obs;
    } });
    computeGAE(B, 0.99, 0.95, B.adv, B.ret);
    let m = 0, v = 0; for (let i = 0; i < N; i++) m += B.adv[i]; m /= N; for (let i = 0; i < N; i++) v += (B.adv[i] - m) ** 2; const sd = Math.sqrt(v / N) + 1e-8; for (let i = 0; i < N; i++) B.adv[i] = (B.adv[i] - m) / sd;
    ac.update(B, { epochs: u < 3 ? 8 : 6, critOnly: u < 3, klBeta: 0.1, logStdRef: -1.6 });
    if (u % 5 === 4) log(`  PPO upd ${u + 1}: 보상/스텝 ${(rs / N).toFixed(3)}`);
  }
  const evP = evaluate(ac.pi, norm);
  log(`PPO ${N_PPO}회: 가중치 상대변화 ${relDiff(base0, flat(ac.pi)).toFixed(4)} · 탐침 행동 평균 |Δμ| ${actDiff(ac.pi)} · 블라인드 완주 ${evP.ok}/${evP.n} · ${evP.dist}m · 차선 ${evP.laneCm}cm · ${JSON.stringify(evP.reasons)}`);
  ac.dispose();
}

// ---- 2b) DAgger (β: 0.5 → 0, 라운드마다 정책 주행 2,000스텝에 전문가 레이블 → 누적 BC)
{
  const ac = mk(); ac.actor.setWeights(W0); ac.sync();
  let dO = nObs, dA = act, dN = N0; const nb = new Float32Array(OBS_N);
  for (let r = 0; r < N_DAG; r++) {
    const beta = N_DAG > 1 ? 0.5 * (1 - r / (N_DAG - 1)) : 0, n = 2000, o2 = new Float32Array(n * OBS_N), a2 = new Float32Array(n * ACT_N), e = new DrivingEnv();
    let ob = e.reset(seedTrain(), LV);
    for (let i = 0; i < n; i++) { const ea = e.expertAct(); norm.apply(ob, nb); o2.set(nb, i * OBS_N); a2.set(ea, i * ACT_N); const st = e.step(rng.next() < beta ? ea : Array.from(ac.pi.forward(nb))); ob = st.obs; if (st.done || st.truncated) ob = e.reset(seedTrain(), LV); }
    const NO = new Float32Array((dN + n) * OBS_N), NA = new Float32Array((dN + n) * ACT_N); NO.set(dO); NO.set(o2, dN * OBS_N); NA.set(dA); NA.set(a2, dN * ACT_N); dO = NO; dA = NA; dN += n;
    ac.bcFit(dO, dA, { epochs: 3 });
  }
  const evD = evaluate(ac.pi, norm);
  log(`DAgger ${N_DAG}라운드: 가중치 상대변화 ${relDiff(base0, flat(ac.pi)).toFixed(4)} · 탐침 행동 평균 |Δμ| ${actDiff(ac.pi)} · 블라인드 완주 ${evD.ok}/${evD.n} · ${evD.dist}m · 차선 ${evD.laneCm}cm · ${JSON.stringify(evD.reasons)}`);
  ac.dispose();
}
log(`텐서 ${tf.memory().numTensors}`);
