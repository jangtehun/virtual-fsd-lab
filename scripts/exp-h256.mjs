// ============================================================================
//  실험: 은닉 256 · BC → DAgger → PPO (학습 시드 1개 실행; 3개 이상을 따로 돌려 비교)
//   node scripts/exp-h256.mjs --seed 1 [--out experiments/h256] [--bc 40000] [--rounds 3] [--rs 30000] [--upd 80]
//  출력(기존 public/models는 건드리지 않음): <out>/seed<s>/{config.json, control-ppo0.json, ppo.json, results.json}
//   - control-ppo0: BC + DAgger 직후 (PPO 업데이트 0회 대조군)
//   - ppo: 같은 출발점에서 PPO <upd>회 (마지막 정책, 체크포인트 선택 없음)
//  전문가 함수 사용처: BC 시연·DAgger 레이블(학습 데이터)과 '정체' 채점뿐. PPO 롤아웃·평가의 행동은 정책만 결정(교관 OFF).
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import path from 'node:path';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm, FRAME_N, STACK_N, OBS_SEG } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';
import { evalSuite, fmtRow, LEVEL_NAME, EVAL_BASE } from './lib/evalSuite.mjs';

await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const CFG = {
  seed: Number(sArg('seed', 1)), hid: 256, bc: Number(sArg('bc', 40000)), bcEpochs: 10, rounds: Number(sArg('rounds', 3)), roundSteps: Number(sArg('rs', 30000)), roundEpochs: 4,
  betaStart: 0.5, mix: [[3, 0.7], [1, 0.15], [2, 0.15]], dart: { steer: 0.08, accel: 0.15 },
  ppo: { updates: Number(sArg('upd', 80)), envLevels: [3, 3, 3, 3, 3, 3, 1, 2], T: 256, epochs: 6, critWarm: 5, klBeta: 0.1, logStdRef: -1.6, gamma: 0.99, lam: 0.95, instructor: 0 },
  trainSeedRange: [1, 800000], evalSeeds: [EVAL_BASE, EVAL_BASE + Number(sArg('eval', 50)) - 1], valSeeds: [500000, 500019], evalN: Number(sArg('eval', 50)),
};
const OUT = path.join(sArg('out', 'experiments/h256'), `seed${CFG.seed}`);
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, 'config.json'), JSON.stringify({ ...CFG, startedAt: new Date().toISOString(), node: process.version }, null, 1));
const T0 = Date.now(), log = (...a) => console.log(`[s${CFG.seed} ${((Date.now() - T0) / 60000).toFixed(1)}분]`, ...a);
const rng = new RNG(90000 + CFG.seed);
const used = new Set();
const trainSeed = () => { const s = CFG.trainSeedRange[0] + rng.int(CFG.trainSeedRange[1]); used.add(s); return s; };

// ---------------------------------------------------------- BC · DAgger ----
function collect(n, pi, beta, norm) {
  const X = new Float32Array(n * OBS_N), Y = new Float32Array(n * ACT_N), env = new DrivingEnv(), nb = new Float32Array(OBS_N);
  let i = 0; const ends = {};
  for (const [lv, frac] of CFG.mix) {
    const target = Math.round(n * frac); let c = 0, o = env.reset(trainSeed(), lv), nS = 0, nA = 0;
    while (c < target && i < n) {
      const ea = env.expertAct();                       // 레이블 (학습 데이터 전용)
      X.set(o, i * OBS_N); Y.set(ea, i * ACT_N); i++; c++;
      let a;
      if (!pi) { nS = 0.8 * nS + 0.6 * CFG.dart.steer * rng.gauss(); nA = 0.8 * nA + 0.6 * CFG.dart.accel * rng.gauss(); a = [ea[0] + nS, ea[1] + nA]; }
      else a = rng.next() < beta ? ea : Array.from(pi.forward(norm.apply(o, nb)));
      const r = env.step(a); o = r.obs;
      if (r.done || r.truncated) { if (r.info.reason) ends[r.info.reason] = (ends[r.info.reason] || 0) + 1; o = env.reset(trainSeed(), lv); }
    }
  }
  return { X: X.subarray(0, i * OBS_N), Y: Y.subarray(0, i * ACT_N), n: i, ends };
}
const flat = (pi) => Float32Array.from(pi.layers.flatMap((l) => [...l.W, ...l.b]));
const relDiff = (a, b) => { let d = 0, n = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; n += b[i] ** 2; } return Math.sqrt(d / n); };
const clone = (pi) => new JSPolicy(pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));

const d0 = collect(CFG.bc, null, 1, null);
const norm = new ObsNorm(OBS_N); for (let i = 0; i < d0.n; i++) norm.update(d0.X.subarray(i * OBS_N, (i + 1) * OBS_N)); norm.freeze();
const normAll = (X, n) => { const o = new Float32Array(n * OBS_N); for (let i = 0; i < n; i++) norm.apply(X.subarray(i * OBS_N, (i + 1) * OBS_N), o.subarray(i * OBS_N, (i + 1) * OBS_N)); return o; };
let DX = normAll(d0.X, d0.n), DY = d0.Y.slice(), DN = d0.n;
const ac = new ActorCritic(OBS_N, ACT_N, { hid: CFG.hid, seed: CFG.seed, logStd0: CFG.ppo.logStdRef });
const wInit = flat(ac.pi);
let h = ac.bcFit(DX, DY, { epochs: CFG.bcEpochs });
const hist = { bc: h.slice(), dagger: [] };
log(`BC ${DN}표본 · MSE ${h[h.length - 1].toFixed(4)} · 초기화 대비 가중치 변화 ${relDiff(flat(ac.pi), wInit).toFixed(3)} · 파라미터 ${ac.actor.countParams()}`);
for (let r = 0; r < CFG.rounds; r++) {
  const beta = CFG.rounds > 1 ? CFG.betaStart * (1 - r / (CFG.rounds - 1)) : 0, d = collect(CFG.roundSteps, ac.pi, beta, norm);
  const NX = new Float32Array((DN + d.n) * OBS_N), NY = new Float32Array((DN + d.n) * ACT_N);
  NX.set(DX); NX.set(normAll(d.X, d.n), DN * OBS_N); NY.set(DY); NY.set(d.Y, DN * ACT_N); DX = NX; DY = NY; DN += d.n;
  const before = flat(ac.pi); h = ac.bcFit(DX, DY, { epochs: CFG.roundEpochs }); hist.dagger.push(h[h.length - 1]);
  log(`DAgger ${r + 1}/${CFG.rounds} β=${beta.toFixed(2)} · 정책 주행 종료 ${JSON.stringify(d.ends)} · ${DN}표본 · MSE ${h[h.length - 1].toFixed(4)} · 가중치 변화 ${relDiff(flat(ac.pi), before).toFixed(3)}`);
}
DX = DY = null;
const meta = (stage) => ({ obsNorm: norm.toJSON(), obs: { frame: FRAME_N, stack: STACK_N, seg: OBS_SEG }, hid: CFG.hid, seed: CFG.seed, stage, trainedAt: new Date().toISOString(), config: CFG });
const control = clone(ac.pi), wControl = flat(control);
fs.writeFileSync(path.join(OUT, 'control-ppo0.json'), JSON.stringify({ ...ac.exportActor(), ...meta('BC + DAgger (PPO 0회 대조군)') }));

// ---------------------------------------------------------------- PPO ----
const P = CFG.ppo, O = OBS_N, A = ACT_N, NE = P.envLevels.length, N = NE * P.T;
const B = { obs: new Float32Array(N * O), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
const envs = P.envLevels.map((lv) => { const e = new DrivingEnv({ instructorK: P.instructor }); e.lv = lv; e._o = e.reset(trainSeed(), lv); return e; });
const nb = new Float32Array(O), nb2 = new Float32Array(O), curve = [];
for (let u = 0; u < P.updates; u++) {
  const std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr; let rs = 0, fails = 0, eps = 0;
  envs.forEach((e, k) => {
    for (let t = 0; t < P.T; t++) {
      const i = k * P.T + t; norm.apply(e._o, nb); B.obs.set(nb, i * O);
      const mu = ac.pi.forward(nb), a = [0, 0]; let lp = 0;
      for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
      B.act.set(a, i * A); B.logp[i] = lp; B.muRef.set(control.forward(nb), i * A); B.val[i] = ac.value(nb);
      const r = e.step(a); rs += r.reward;
      B.rew[i] = r.reward; B.done[i] = r.done ? 1 : 0; B.trunc[i] = r.truncated || t === P.T - 1 ? 1 : 0;
      B.nextVal[i] = r.done ? 0 : ac.value(norm.apply(r.obs, nb2));
      if (r.done || r.truncated) { eps++; if (r.info.reason) fails++; e._o = e.reset(trainSeed(), e.lv); } else e._o = r.obs;
    }
  });
  computeGAE(B, P.gamma, P.lam, B.adv, B.ret);
  let m = 0, v = 0; for (let i = 0; i < N; i++) m += B.adv[i]; m /= N; for (let i = 0; i < N; i++) v += (B.adv[i] - m) ** 2; const sd = Math.sqrt(v / N) + 1e-8; for (let i = 0; i < N; i++) B.adv[i] = (B.adv[i] - m) / sd;
  const st = ac.update(B, { epochs: u < P.critWarm ? 8 : P.epochs, critOnly: u < P.critWarm, klBeta: P.klBeta, logStdRef: P.logStdRef });
  curve.push({ u, rew: +(rs / N).toFixed(4), fails, eps, vf: +st.vf.toFixed(3), kl: +st.kl.toFixed(4) });
  if (u % 10 === 9) log(`PPO ${u + 1}/${P.updates} · 보상/스텝 ${(rs / N).toFixed(3)} · 실패 ${fails}/${eps} · V손실 ${st.vf.toFixed(3)} · KL(대조군) ${st.kl.toFixed(3)}`);
}
const wPPO = flat(ac.pi);
fs.writeFileSync(path.join(OUT, 'ppo.json'), JSON.stringify({ ...ac.exportActor(), ...meta(`BC + DAgger + PPO ${P.updates}회`) }));

// ------------------------------------------------------------- 평가 ----
const inEval = [...used].filter((s) => s >= CFG.evalSeeds[0] && s <= CFG.evalSeeds[1]).length + [...used].filter((s) => s >= CFG.valSeeds[0] && s <= CFG.valSeeds[1]).length;
log(`학습에 쓴 도로 시드 ${used.size}개 · 평가/검증 시드와 겹침 ${inEval}개`);
if (inEval) throw new Error('학습·평가 시드 겹침');
const res = { seed: CFG.seed, usedTrainSeeds: used.size, seedOverlap: inEval, mse: hist, curve,
  weights: { bcFromInit: relDiff(wControl, wInit), ppoFromControl: relDiff(wPPO, wControl) }, eval: {}, val: {} };
// 탐침: PPO가 행동을 실제로 바꿨는지 (L3 블라인드 첫 시드 궤적의 관측 300개에서 |Δμ|)
{ const env = new DrivingEnv(); let o = env.reset(EVAL_BASE, 3), s = 0, k = 0;
  for (let t = 0; t < 300; t++) { const x = norm.apply(o, new Float32Array(O)), a = control.forward(x), a0 = [a[0], a[1]], b = ac.pi.forward(x); s += Math.abs(b[0] - a0[0]) + Math.abs(b[1] - a0[1]); k++; const r = env.step(a0); o = r.obs; if (r.done || r.truncated) o = env.reset(EVAL_BASE + 1, 3); }
  res.weights.ppoActionDelta = s / k / 2; }
log(`가중치: BC+DAgger(초기화 대비) ${res.weights.bcFromInit.toFixed(3)} · PPO(대조군 대비) ${res.weights.ppoFromControl.toFixed(4)} · 탐침 |Δμ| ${res.weights.ppoActionDelta.toFixed(4)}`);
for (const [name, pi] of [['control', control], ['ppo', ac.pi]]) {
  res.eval[name] = evalSuite(pi, norm, [3, 5, 1, 2], CFG.evalN);
  res.val[name] = evalSuite(pi, norm, [3, 5], 20, CFG.valSeeds[0]);     // 시드 간 챔피언 선택용 (블라인드와 분리)
  for (const lv of [3, 5, 1, 2]) log(`${name === 'control' ? 'PPO 0회 대조군' : 'PPO'} ${LEVEL_NAME[lv]}: ${fmtRow(res.eval[name][lv])}`);
}
res.finishedAt = new Date().toISOString(); res.minutes = (Date.now() - T0) / 60000;
fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify(res, null, 1));
log('완료 →', OUT);
