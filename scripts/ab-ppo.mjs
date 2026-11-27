// ============================================================================
//  A/B 실험: 같은 출발 정책 · 같은 환경 시드 · 같은 표본 난수 · 같은 업데이트 예산에서 학습 방식만 바꿔 비교
//   변형: base (현재 보상) | lateral (MetaDrive 차선 중앙 계수 보상) | sb3 (리턴 기반 보상 정규화 + 엔트로피 보너스)
//   평가: 마지막 정책(체크포인트 선택 없음) · 블라인드 시드 900000~ · L3(학습 도시) · L5(미학습 변형 도시) · L1 · L2
//  사용: node scripts/ab-ppo.mjs --variant lateral --seed 1 --upd 60 [--from public/models/ppo-l3-candidate.json] [--out 결과.json]
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE, policyFromJSON } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';

await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const V = sArg('variant', 'base'), SEED = Number(sArg('seed', 1)), U = Number(sArg('upd', 60)), NEVAL = Number(sArg('eval', 50));
const FROM = sArg('from', 'public/models/ppo-l3-candidate.json'), OUT = sArg('out', null);
const T0 = Date.now(), log = (...a) => console.log(`[${V} s${SEED} ${((Date.now() - T0) / 1000).toFixed(0)}s]`, ...a);
const rng = new RNG(1000 + SEED);                       // 환경 시드·행동 표본 — 변형과 무관하게 같은 순서
const trainSeed = () => 1 + rng.int(800000);
const LEVELS_MIX = [3, 3, 3, 3, 3, 3, 1, 2], T = 256, O = OBS_N, A = ACT_N, NE = LEVELS_MIX.length, N = NE * T;

const prev = JSON.parse(fs.readFileSync(FROM, 'utf8')), norm = ObsNorm.fromJSON(prev.obsNorm);
const ac = new ActorCritic(O, A, { seed: SEED }); ac.loadActor(prev);
const ref = new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));
const envOpts = V === 'lateral' ? { reward: 'lateral' } : {};
const envs = LEVELS_MIX.map((lv) => { const e = new DrivingEnv(envOpts); e.lv = lv; e._o = e.reset(trainSeed(), lv); e._ret = 0; return e; });
const B = { obs: new Float32Array(N * O), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
// SB3 VecNormalize의 보상 정규화: 할인 리턴의 이동 분산으로 보상을 나눔 (평균은 빼지 않음)
const retRms = { mean: 0, var: 1, count: 1e-4 };
const rmsUpdate = (xs) => { const n = xs.length; let m = 0; for (const x of xs) m += x; m /= n; let v = 0; for (const x of xs) v += (x - m) ** 2; v /= n; const d = m - retRms.mean, tot = retRms.count + n; retRms.mean += (d * n) / tot; retRms.var = (retRms.var * retRms.count + v * n + (d * d * retRms.count * n) / tot) / tot; retRms.count = tot; };

const nb = new Float32Array(O), nb2 = new Float32Array(O);
for (let u = 0; u < U; u++) {
  const std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr; let raw = 0;
  envs.forEach((e, k) => {
    const rets = [];
    for (let t = 0; t < T; t++) {
      const i = k * T + t; norm.apply(e._o, nb); B.obs.set(nb, i * O);
      const mu = ac.pi.forward(nb), a = [0, 0]; let lp = 0;
      for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
      B.act.set(a, i * A); B.logp[i] = lp; B.muRef.set(ref.forward(nb), i * A); B.val[i] = ac.value(nb);
      const r = e.step(a); raw += r.reward;
      if (V === 'sb3') { e._ret = e._ret * 0.99 + r.reward; rets.push(e._ret); }
      B.rew[i] = V === 'sb3' ? Math.max(-10, Math.min(10, r.reward / Math.sqrt(retRms.var + 1e-8))) : r.reward;
      B.done[i] = r.done ? 1 : 0; B.trunc[i] = r.truncated || t === T - 1 ? 1 : 0;
      B.nextVal[i] = r.done ? 0 : ac.value(norm.apply(r.obs, nb2));
      if (r.done || r.truncated) e._ret = 0;
      e._o = r.truncated || r.info.reset ? e.reset(trainSeed(), e.lv) : r.obs;
    }
    if (V === 'sb3') rmsUpdate(rets);
  });
  computeGAE(B, 0.99, 0.95, B.adv, B.ret);
  let m = 0, v = 0; for (let i = 0; i < N; i++) m += B.adv[i]; m /= N; for (let i = 0; i < N; i++) v += (B.adv[i] - m) ** 2; const sd = Math.sqrt(v / N) + 1e-8; for (let i = 0; i < N; i++) B.adv[i] = (B.adv[i] - m) / sd;
  const st = ac.update(B, { epochs: u < 5 ? 8 : 6, critOnly: u < 5, klBeta: 0.1, logStdRef: -1.6, entCoef: V === 'sb3' ? 0.003 : 0 });
  if (u % 10 === 9) log(`upd ${u + 1}: 원보상/스텝 ${(raw / N).toFixed(3)} · V손실 ${st.vf.toFixed(3)} · KL(출발) ${st.kl.toFixed(3)} · σ ${Array.from(ac.logStdArr, (x) => Math.exp(x).toFixed(2)).join('/')}`);
}

function evaluate(pi, level) {
  const env = new DrivingEnv(), R = { ok: 0, reasons: {}, dist: 0, lane: 0, ln: 0, sig: 0, turns: 0, miss: 0 };
  for (let s = 0; s < NEVAL; s++) {
    let o = env.reset(900000 + s, level), r;
    do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
    const mm = env.summary(); R.dist += mm.dist; R.sig += mm.signals; R.turns += mm.turns; R.miss += mm.turnMiss; if (mm.laneErr !== null) { R.lane += mm.laneErr; R.ln++; }
    if (r.info.reason) R.reasons[r.info.reason] = (R.reasons[r.info.reason] || 0) + 1; else R.ok++;
  }
  const red = R.reasons.redlight || 0;
  return { ok: R.ok, n: NEVAL, dist: Math.round(R.dist / NEVAL), laneCm: R.ln ? +(R.lane / R.ln * 100).toFixed(1) : null, redRate: +(red / Math.max(1, R.sig + red)).toFixed(3), turnMiss: `${R.miss}/${R.turns + R.miss}`, collision: R.reasons.collision || 0, reasons: R.reasons };
}
const res = { variant: V, seed: SEED, updates: U, from: FROM };
for (const lv of [3, 5, 1, 2]) { res['L' + lv] = evaluate(ac.pi, lv); log(`블라인드 L${lv}: 완주 ${res['L' + lv].ok}/${NEVAL} · ${res['L' + lv].dist}m · 차선 ${res['L' + lv].laneCm}cm · 신호위반율 ${res['L' + lv].redRate} · 회전실패 ${res['L' + lv].turnMiss} · ${JSON.stringify(res['L' + lv].reasons)}`); }
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ ...res, actor: ac.exportActor(), obsNorm: prev.obsNorm }));
