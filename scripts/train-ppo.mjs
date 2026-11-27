// ============================================================================
//  V3 PPO 학습 파이프라인 (Node · TF.js cpu)   npm run train:ppo [-- --l1 60 --l2 120 --bc 50000]
//   1) DART 잡음 전문가 시연 수집 (L1~L4 혼합) → ObsNorm 적합 후 고정
//   2) BC 사전학습 (Actor MSE)  → BC 단독 블라인드 평가
//   3) Critic 웜업 (Actor 동결, 5회 업데이트)
//   4) 커리큘럼 PPO L1 → L2 (교관 κ 감쇠, BC KL 앵커, 교관 샘플 BC 보조 손실)
//   5) 50시드 블라인드 결정론 평가 (교관·전문가 완전 OFF) → public/models/ppo-champion.json
//  전문가는 1)의 레이블과 학습 중 교관에서만 쓰이며, 평가·내보낸 정책에는 관여하지 않는다.
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import path from 'node:path';
import { DrivingEnv, ACT_N, LEVELS } from '../src/rl/env.js';
import { OBS_N, ObsNorm, FRAME_N, STACK_N, OBS_SEG } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';

await tf.setBackend('cpu');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? Number(process.argv[i + 1]) : d; };
const CFG = {
  bcSteps: arg('bc', 50000), bcEpochs: arg('bcEpochs', 15), dartSteer: 0.08, dartAccel: 0.15,
  envs: 8, T: 256, epochs: 6, batch: 256, gamma: 0.99, lam: 0.95, clip: 0.2,
  critWarm: 5, maxUpd: { 1: arg('l1', 60), 2: arg('l2', 120) }, promote: { 1: 0.9, 2: 0.8 },
  logStd0: arg('logStd', -1.6), klBeta0: 0.5, klBetaMin: 0.1, bcBeta: 0.5, k0: 1.0,
  evalSeeds: arg('eval', 50), valSeeds: arg('val', 20), out: 'public/models/ppo-champion.json',
};
const T0 = Date.now(), el = () => ((Date.now() - T0) / 1000).toFixed(0) + 's';
const log = (...a) => console.log(`[${el()}]`, ...a);
const rng = new RNG(20261127);
const trainSeed = () => 1 + rng.int(800000);          // 학습 시드: 1 ~ 800000
const EVAL_BASE = 900000, VAL_BASE = 500000;   // 검증 시드(챔피언 선택): 500000 ~                              // 블라인드 평가 시드: 900000 ~ (학습에 쓰지 않음)

// ------------------------------------------------------------ 1) BC 데이터 ----
function collectBC(n) {
  const mix = [[1, 0.3], [2, 0.3], [3, 0.25], [4, 0.15]];
  const obs = new Float32Array(n * OBS_N), act = new Float32Array(n * ACT_N), env = new DrivingEnv();
  let i = 0, eps = 0, fails = {};
  for (const [lv, frac] of mix) {
    const target = Math.round(n * frac) + (lv === 4 ? n : 0);
    let o = env.reset(trainSeed(), lv), cnt = 0, noiseS = 0, noiseA = 0;
    while (cnt < target && i < n) {
      const ea = env.expertAct();
      obs.set(o, i * OBS_N); act.set(ea, i * ACT_N); i++; cnt++;
      // DART: 실행 행동에만 상관 잡음 (레이블은 깨끗한 전문가 행동) → 복귀 상황 시연
      noiseS = 0.8 * noiseS + 0.6 * CFG.dartSteer * rng.gauss(); noiseA = 0.8 * noiseA + 0.6 * CFG.dartAccel * rng.gauss();
      const r = env.step([ea[0] + noiseS, ea[1] + noiseA]);
      o = r.obs;
      if (r.done || r.truncated) { eps++; if (r.info.reason) fails[r.info.reason] = (fails[r.info.reason] || 0) + 1; o = env.reset(trainSeed(), lv); }
    }
  }
  return { obs, act, n: i, eps, fails };
}

// ---------------------------------------------------------------- 평가 ----
function evaluate(policy, norm, level, nSeeds, { expert = false, base = EVAL_BASE } = {}) {
  const env = new DrivingEnv(), nb = new Float32Array(OBS_N), res = { ok: 0, n: nSeeds, reasons: {}, dist: 0, lane: 0, laneN: 0 };
  for (let s = 0; s < nSeeds; s++) {
    let o = env.reset(base + s, level), r;
    do {
      const a = expert ? env.expertAct() : Array.from(policy.forward(norm.apply(o, nb)));
      r = env.step(a); o = r.obs;
    } while (!r.done && !r.truncated);
    const sm = env.summary();
    if (r.info.reason) res.reasons[r.info.reason] = (res.reasons[r.info.reason] || 0) + 1; else res.ok++;
    res.dist += sm.dist; if (sm.laneErr !== null) { res.lane += sm.laneErr; res.laneN++; }
  }
  return { completion: res.ok / nSeeds, reasons: res.reasons, meanDist: res.dist / nSeeds, laneErr: res.laneN ? res.lane / res.laneN : null, n: nSeeds };
}
const fmt = (e) => `완주 ${(e.completion * 100).toFixed(0)}% (${Math.round(e.completion * e.n)}/${e.n}) · 평균 ${e.meanDist.toFixed(0)}m · 차선오차 ${e.laneErr === null ? '-' : (e.laneErr * 100).toFixed(1) + 'cm'} · 실패 ${JSON.stringify(e.reasons)}`;

// ---------------------------------------------------------------- PPO ----
class Runner {
  constructor(n) {
    this.envs = Array.from({ length: n }, () => new DrivingEnv()); this.obs = []; this.win = [];
    const O = OBS_N, A = ACT_N, N = n * CFG.T;
    this.buf = { obs: new Float32Array(N * O), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
    this.bc = { obs: new Float32Array(30000 * O), act: new Float32Array(30000 * A), n: 0, w: 0 };
  }
  setLevel(lv, k) { this.level = lv; this.win = []; this.envs.forEach((e, i) => { e.instructor.k = k; e.bcBuffer = []; this.obs[i] = e.reset(trainSeed(), lv); e._epRet = 0; e._epInt = 0; }); }
  setK(k) { this.envs.forEach((e) => (e.instructor.k = k)); }
  collect(ac, ref, norm) {
    const B = this.buf, O = OBS_N, A = ACT_N, std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr;
    const nb = new Float32Array(O), nb2 = new Float32Array(O);
    let eps = 0;
    this.envs.forEach((env, e) => {
      for (let t = 0; t < CFG.T; t++) {
        const i = e * CFG.T + t;
        norm.apply(this.obs[e], nb); B.obs.set(nb, i * O);
        const mu = ac.pi.forward(nb), a = [0, 0];
        let lp = 0;
        for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
        B.act.set(a, i * A); B.logp[i] = lp; B.muRef.set(ref.forward(nb), i * A);
        B.val[i] = ac.vf.forward(nb)[0];
        const r = env.step(a);
        B.rew[i] = r.reward; B.done[i] = r.done ? 1 : 0; B.trunc[i] = r.truncated || t === CFG.T - 1 ? 1 : 0;
        B.nextVal[i] = r.done ? 0 : ac.vf.forward(norm.apply(r.obs, nb2))[0];
        env._epRet += r.reward; if (r.info.intervened) env._epInt++;
        if (r.done || r.truncated) {
          // 창 통계: 교관 개입 없이 L.seconds를 완주했는가 (개입은 에피소드 구간을 끊지만 리셋은 실패 시에만)
          if (r.truncated || r.info.reset) { this.win.push(r.truncated && env._epInt === 0 ? 1 : 0); if (this.win.length > 50) this.win.shift(); eps++; }
          if (r.info.reset || r.truncated) { this.obs[e] = env.reset(trainSeed(), this.level); env._epRet = 0; env._epInt = 0; }
          else this.obs[e] = r.obs;
        } else this.obs[e] = r.obs;
      }
      // 교관 샘플 → BC 링버퍼 (정규화)
      for (const s of env.bcBuffer) { const w = this.bc.w; this.bc.obs.set(norm.apply(s.obs, nb), w * O); this.bc.act.set(s.act, w * A); this.bc.w = (w + 1) % 30000; this.bc.n = Math.min(30000, this.bc.n + 1); }
      env.bcBuffer.length = 0;
    });
    computeGAE(B, CFG.gamma, CFG.lam, B.adv, B.ret);
    let m = 0, v = 0; for (let i = 0; i < B.n; i++) m += B.adv[i]; m /= B.n; for (let i = 0; i < B.n; i++) v += (B.adv[i] - m) ** 2; const sd = Math.sqrt(v / B.n) + 1e-8;
    for (let i = 0; i < B.n; i++) B.adv[i] = (B.adv[i] - m) / sd;
    let rs = 0; for (let i = 0; i < B.n; i++) rs += B.rew[i];
    return { rewPerStep: rs / B.n, eps };
  }
  winRate() { return this.win.length ? this.win.reduce((a, b) => a + b, 0) / this.win.length : 0; }
}

// =================================================================== 실행 ====
log(`설정 ${JSON.stringify(CFG)}`);
log(`1) DART 전문가 시연 수집 ${CFG.bcSteps} 스텝 (L1 30% · L2 30% · L3 25% · L4 15%)`);
const bcData = collectBC(CFG.bcSteps);
log(`   완료: ${bcData.n} 스텝 · 에피소드 ${bcData.eps} · 잡음 시연 중 종료 ${JSON.stringify(bcData.fails)}`);
const norm = new ObsNorm(OBS_N);
for (let i = 0; i < bcData.n; i++) norm.update(bcData.obs.subarray(i * OBS_N, (i + 1) * OBS_N));
norm.freeze();
const nObs = new Float32Array(bcData.n * OBS_N);
for (let i = 0; i < bcData.n; i++) norm.apply(bcData.obs.subarray(i * OBS_N, (i + 1) * OBS_N), nObs.subarray(i * OBS_N, (i + 1) * OBS_N));

log(`2) BC 사전학습 (Actor ${OBS_N}→64→64→${ACT_N}, MSE, ${CFG.bcEpochs} epoch)`);
const ac = new ActorCritic(OBS_N, ACT_N, { logStd0: CFG.logStd0 });
const bcHist = ac.bcFit(nObs, bcData.act.subarray(0, bcData.n * ACT_N), { epochs: CFG.bcEpochs, onEpoch: (e, l) => { if (e % 5 === 4 || e === 0) log(`   epoch ${e + 1} MSE ${l.toFixed(4)}`); } });
const ref = new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));   // BC 정책 고정 사본 (KL 앵커)
const report = { bc: {}, ppo: {}, expert: {}, curve: [] };
for (const lv of [1, 2]) {
  report.bc[lv] = evaluate(ac.pi, norm, lv, CFG.evalSeeds); log(`   BC 단독 L${lv} 블라인드 ${CFG.evalSeeds}시드: ${fmt(report.bc[lv])}`);
  report.expert[lv] = evaluate(null, norm, lv, CFG.evalSeeds, { expert: true }); log(`   (참고) 전문가 L${lv}: ${fmt(report.expert[lv])}`);
}

const runner = new Runner(CFG.envs);
let upd = 0;
// 챔피언 선택: 검증 시드(평가 시드와 분리)에서 L1+L2 완주율 합 → 동점이면 차선 오차. 후보 0번 = BC 정책
const snap = () => ({ actor: ac.exportActor(), pi: new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act }))) });
function valScore(pi) {
  const a = evaluate(pi, norm, 1, CFG.valSeeds, { base: VAL_BASE }), b = evaluate(pi, norm, 2, CFG.valSeeds, { base: VAL_BASE });
  return { score: a.completion + b.completion - 0.5 * ((a.laneErr ?? 1) + (b.laneErr ?? 1)), l1: a.completion, l2: b.completion, lane: ((a.laneErr ?? 0) + (b.laneErr ?? 0)) / 2 };
}
let best = { ...snap(), upd: 'BC', ...valScore(ac.pi) };
log(`   검증(BC): L1 ${(best.l1 * 100).toFixed(0)}% · L2 ${(best.l2 * 100).toFixed(0)}% · 차선 ${(best.lane * 100).toFixed(1)}cm`);
const maybeBest = () => {
  const v = valScore(ac.pi), take = v.score > best.score;
  log(`   검증 upd ${upd}: L1 ${(v.l1 * 100).toFixed(0)}% · L2 ${(v.l2 * 100).toFixed(0)}% · 차선 ${(v.lane * 100).toFixed(1)}cm${take ? '  ★ 챔피언 갱신' : ''}`);
  if (take) best = { ...snap(), upd, ...v };
};
for (const lv of [1, 2]) {
  log(`3/4) 커리큘럼 ${LEVELS[lv].name}`);
  runner.setLevel(lv, CFG.k0);
  for (let u = 0; u < CFG.maxUpd[lv]; u++, upd++) {
    const prog = u / CFG.maxUpd[lv], k = Math.max(0, CFG.k0 * (1 - prog / 0.7));       // κ: 레벨 예산의 70% 동안 1 → 0
    runner.setK(k);
    const critOnly = upd < CFG.critWarm, klBeta = Math.max(CFG.klBetaMin, CFG.klBeta0 * Math.pow(0.95, upd));
    const c = runner.collect(ac, ref, norm);
    const st = ac.update(runner.buf, { epochs: critOnly ? 8 : CFG.epochs, batch: CFG.batch, clip: CFG.clip, critOnly, klBeta, logStdRef: CFG.logStd0, bcBeta: CFG.bcBeta * k, bc: runner.bc });
    const wr = runner.winRate();
    report.curve.push({ upd, level: lv, k: +k.toFixed(2), rew: +c.rewPerStep.toFixed(4), win: +wr.toFixed(2), vf: +st.vf.toFixed(3), kl: +st.kl.toFixed(4), std: Array.from(ac.logStdArr, (x) => +Math.exp(x).toFixed(3)) });
    if (u % 5 === 0 || u === CFG.maxUpd[lv] - 1)
      log(`   upd ${upd}${critOnly ? ' [Critic 웜업]' : ''} κ=${k.toFixed(2)} 보상/스텝 ${c.rewPerStep.toFixed(3)} · 최근50 개입없는 완주 ${(wr * 100).toFixed(0)}% · V손실 ${st.vf.toFixed(3)} · KL(BC) ${st.kl.toFixed(4)} · σ ${Array.from(ac.logStdArr, (x) => Math.exp(x).toFixed(2)).join('/')} · epoch ${st.epochs}${st.stopped ? '(KL조기종료)' : ''} · 교관샘플 ${runner.bc.n}`);
    // 승격: κ=0 구간에서 창 완주율 기준 충족 + 20시드 블라인드 평가
    if (!critOnly && upd % 10 === 9) maybeBest();
    if (k === 0 && u % 5 === 0 && runner.win.length >= 30 && wr >= CFG.promote[lv]) {
      const ev = evaluate(ac.pi, norm, lv, 20);
      log(`   승격 심사 L${lv} 20시드: ${fmt(ev)}`);
      if (ev.completion >= CFG.promote[lv]) { log(`   → L${lv} 승격`); break; }
    }
  }
}

log(`5) 최종 블라인드 평가 (${CFG.evalSeeds}시드 · 결정론 · 교관/전문가 OFF)`);
maybeBest();
report.final = {};
for (const lv of [1, 2]) { report.final[lv] = evaluate(ac.pi, norm, lv, CFG.evalSeeds); log(`   (참고) 마지막 정책 L${lv}: ${fmt(report.final[lv])}`); }
log(`   챔피언 = ${best.upd === 'BC' ? 'BC 정책 (PPO가 검증에서 BC를 넘지 못함)' : 'PPO upd ' + best.upd}`);
for (const lv of [1, 2]) { report.ppo[lv] = evaluate(best.pi, norm, lv, CFG.evalSeeds); log(`   챔피언 L${lv}: ${fmt(report.ppo[lv])}`); }

const schema = `${FRAME_N}x${STACK_N}|${JSON.stringify(OBS_SEG)}|act${ACT_N}`;
const out = {
  ...best.actor, champion: best.upd,
  critic: ac.critic.getWeights().map((w) => ({ shape: w.shape, data: Buffer.from(w.dataSync().buffer).toString('base64') })),
  obsNorm: norm.toJSON(), obs: { frame: FRAME_N, stack: STACK_N, seg: OBS_SEG }, schema,
  trainedAt: new Date().toISOString(), updates: upd, config: CFG,
  metrics: { bcLoss: bcHist, bcOnly: report.bc, ppo: report.ppo, finalPolicy: report.final, expert: report.expert, evalSeeds: `${EVAL_BASE}..${EVAL_BASE + CFG.evalSeeds - 1}` }, curve: report.curve,
};
fs.mkdirSync(path.dirname(CFG.out), { recursive: true });
fs.writeFileSync(CFG.out, JSON.stringify(out));
log(`내보내기 ${CFG.out} (${(fs.statSync(CFG.out).size / 1024).toFixed(0)} KB) · 텐서 ${tf.memory().numTensors}`);
