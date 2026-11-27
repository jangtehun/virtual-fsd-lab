// ============================================================================
//  V3 PPO L3 단계 (신호 정지 · 교차로 회전)   npm run train:ppo:l3 [-- --from <챔피언.json> --upd 150]
//   0) L1~L2 챔피언(Actor + ObsNorm) 불러오기 — ObsNorm은 고정 그대로 사용
//   1) L3 BC Warm-Start: DART 잡음 전문가 시연 (L3 70% · L1 15% · L2 15%) → 챔피언 Actor에서 이어서 미세조정
//   2) 비대칭 Critic 웜업: Critic = 관측 135 + 특권 상태 9 (Actor 동결, 5회)
//   3) PPO: 환경 8개 중 6개 L3 · L1 1개 · L2 1개 (망각 방지), 교관 κ 감쇠, BC KL 앵커, 교관 샘플 BC 보조 손실
//   4) 검증 시드(500000~)로 챔피언 선택 → 블라인드 50시드(900000~) 결정론 평가, 교관·전문가 OFF
//   5) 통과 기준(L3 완주 ≥ 80%, L1·L2 퇴보 ≤ 2시드)을 넘으면 public/models/ppo-champion.json 갱신, 아니면 후보 파일로만 저장
//  특권 상태는 Critic 학습에만 쓰이며 내보내는 파일에는 Actor만 들어간다.
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { DrivingEnv, ACT_N, PRIV_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm, FRAME_N, STACK_N, OBS_SEG } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE, policyFromJSON } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';
import { nextSignal } from '../src/agents/expert.js';

await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const arg = (k, d) => Number(sArg(k, d));
const CFG = {
  from: sArg('from', 'public/models/ppo-champion.json'), bcSteps: arg('bc', 50000), bcEpochs: arg('bcEpochs', 15), dartSteer: 0.08, dartAccel: 0.15,
  envLevels: [3, 3, 3, 3, 3, 3, 1, 2], T: 256, epochs: 6, batch: 256, gamma: 0.99, lam: 0.95, clip: 0.2,
  critWarm: 5, updates: arg('upd', 150), kFrac: 0.6, logStdRef: -1.6, klBeta0: 0.5, klBetaMin: 0.1, bcBeta: 0.5, k0: 1.0,
  oversample: arg('os', 0) > 0, dagger: arg('dagger', 0), daggerSteps: arg('daggerSteps', 40000), daggerEpochs: arg('daggerEpochs', 4),
  evalSeeds: arg('eval', 50), valSeeds: arg('val', 20), asym: sArg('asym', '1') === '1',
  gate: { l3: 0.8, retain: 2 }, out: sArg('out', 'public/models/ppo-champion.json'), candidate: sArg('candidate', 'public/models/ppo-l3-candidate.json'),
};
const T0 = Date.now(), log = (...a) => console.log(`[${((Date.now() - T0) / 1000).toFixed(0)}s]`, ...a);
const rng = new RNG(20261128), trainSeed = () => 1 + rng.int(800000);
const EVAL_BASE = 900000, VAL_BASE = 500000;

// ------------------------------------------------------------- 평가 ----
function evaluate(pi, norm, level, n, base = EVAL_BASE) {
  const env = new DrivingEnv(), nb = new Float32Array(OBS_N);
  const R = { ok: 0, reasons: {}, dist: 0, lane: 0, laneN: 0, turns: 0, turnMiss: 0, signals: 0, n };
  for (let s = 0; s < n; s++) {
    let o = env.reset(base + s, level), r;
    do { r = env.step(pi ? Array.from(pi.forward(norm.apply(o, nb))) : env.expertAct()); o = r.obs; } while (!r.done && !r.truncated);
    const m = env.summary();
    if (r.info.reason) R.reasons[r.info.reason] = (R.reasons[r.info.reason] || 0) + 1; else R.ok++;
    R.dist += m.dist; R.turns += m.turns; R.turnMiss += m.turnMiss; R.signals += m.signals;
    if (m.laneErr !== null) { R.lane += m.laneErr; R.laneN++; }
  }
  const red = R.reasons.redlight || 0, col = R.reasons.collision || 0;
  return { completion: R.ok / n, ok: R.ok, n, reasons: R.reasons, meanDist: R.dist / n, laneErr: R.laneN ? R.lane / R.laneN : null,
    turns: R.turns, turnMiss: R.turnMiss, turnViolRate: R.turns + R.turnMiss ? R.turnMiss / (R.turns + R.turnMiss) : 0,
    signals: R.signals, redViol: red, redViolRate: R.signals + red ? red / (R.signals + red) : 0, collisionRate: col / n };
}
const pct = (x) => (x * 100).toFixed(1) + '%';
const fmt = (e) => `완주 ${e.ok}/${e.n} (${pct(e.completion)}) · 평균 ${e.meanDist.toFixed(0)}m · 차선 ${e.laneErr === null ? '-' : (e.laneErr * 100).toFixed(1) + 'cm'}` +
  ` · 신호위반 ${e.redViol}/${e.signals + e.redViol}교차 (${pct(e.redViolRate)}) · 회전위반 ${e.turnMiss}/${e.turns + e.turnMiss}회 (${pct(e.turnViolRate)}) · 충돌률 ${pct(e.collisionRate)} · 실패 ${JSON.stringify(e.reasons)}`;

// ------------------------------------------------------- 0) 불러오기 ----
const prev = JSON.parse(fs.readFileSync(CFG.from, 'utf8'));
const norm = ObsNorm.fromJSON(prev.obsNorm), prevPi = policyFromJSON(prev);
log(`설정 ${JSON.stringify({ ...CFG, envLevels: CFG.envLevels.join('') })}`);
log(`0) 이전 챔피언 ${CFG.from} (학습 ${prev.trainedAt}, ${prev.champion ?? '-'})`);
const base = {};
for (const lv of [1, 2, 3]) { base[lv] = evaluate(prevPi, norm, lv, CFG.evalSeeds); log(`   이전 챔피언 L${lv} 블라인드: ${fmt(base[lv])}`); }
const expertL3 = evaluate(null, norm, 3, CFG.evalSeeds); log(`   (참고) 전문가 L3 블라인드: ${fmt(expertL3)}`);

// 학습 데이터 재가중(학습 전용, 특권 정보는 표본 반복 횟수에만 쓰이고 관측에는 들어가지 않음):
//  회전 지시·회전 경로 위 ×4, 적·황색 신호 정지선 40m 이내 접근 ×3
function repeatOf(env) {
  if (!CFG.oversample || !env.nav) return 1;
  if (env.nav.turnCmd !== 0 || env.world.network.isConnector(env.ego.route.path)) return 4;
  const ns = nextSignal(env.world, env.ego);
  return ns && ns.state !== 'green' && ns.stopDist > -2 && ns.stopDist < 40 ? 3 : 1;
}

// -------------------------------------------------- 1) L3 BC Warm-Start ----
function collectBC(n, mix) {
  const obs = new Float32Array(n * OBS_N), act = new Float32Array(n * ACT_N), env = new DrivingEnv();
  let i = 0, eps = 0; const fails = {};
  mix.forEach(([lv, frac], mi) => {
    const target = mi === mix.length - 1 ? n - i : Math.round(n * frac);
    let o = env.reset(trainSeed(), lv), cnt = 0, nS = 0, nA = 0;
    while (cnt < target && i < n) {
      const ea = env.expertAct();
      for (let q = repeatOf(env); q > 0 && i < n; q--) { obs.set(o, i * OBS_N); act.set(ea, i * ACT_N); i++; cnt++; }
      nS = 0.8 * nS + 0.6 * CFG.dartSteer * rng.gauss(); nA = 0.8 * nA + 0.6 * CFG.dartAccel * rng.gauss();
      const r = env.step([ea[0] + nS, ea[1] + nA]); o = r.obs;
      if (r.done || r.truncated) { eps++; if (r.info.reason) fails[r.info.reason] = (fails[r.info.reason] || 0) + 1; o = env.reset(trainSeed(), lv); }
    }
  });
  return { obs, act, n: i, eps, fails };
}
log(`1) L3 BC Warm-Start: DART 시연 ${CFG.bcSteps} 스텝 (L1 15% · L2 15% · L3 70%)`);
const bcd = collectBC(CFG.bcSteps, [[1, 0.15], [2, 0.15], [3, 0.7]]);
log(`   수집 ${bcd.n} 스텝 · 에피소드 ${bcd.eps} · 잡음 중 종료 ${JSON.stringify(bcd.fails)}`);
const nObs = new Float32Array(bcd.n * OBS_N);
for (let i = 0; i < bcd.n; i++) norm.apply(bcd.obs.subarray(i * OBS_N, (i + 1) * OBS_N), nObs.subarray(i * OBS_N, (i + 1) * OBS_N));
const ac = new ActorCritic(OBS_N, ACT_N, { privN: CFG.asym ? PRIV_N : 0, lrBC: 5e-4 });
ac.loadActor(prev);
if (ac.actor.inputs[0].shape[1] !== OBS_N) throw new Error('Actor 입력은 물리 센서 관측만이어야 합니다');
const bcHist = ac.bcFit(nObs, bcd.act, { epochs: CFG.bcEpochs, onEpoch: (e, l) => { if (e % 5 === 4 || e === 0) log(`   epoch ${e + 1} MSE ${l.toFixed(4)}`); } });
// 1b) DAgger: 현재 정책이 운전(확률 β로 전문가)하며 방문한 상태에 전문가 레이블을 붙여 데이터셋에 누적 → BC 재학습
//      전문가는 학습용 레이블에만 쓰이고 평가·추론에는 관여하지 않는다
let dsObs = nObs, dsAct = bcd.act, dsN = bcd.n;
for (let r = 0; r < CFG.dagger; r++) {
  const beta = Math.max(0, 0.5 * (1 - r / Math.max(1, CFG.dagger - 1))), n = CFG.daggerSteps;
  const o2 = new Float32Array(n * OBS_N), a2 = new Float32Array(n * ACT_N), env = new DrivingEnv(), nb = new Float32Array(OBS_N);
  const mix = [[3, 0.8], [1, 0.1], [2, 0.1]]; let i = 0; const fails = {};
  for (const [lv, frac] of mix) {
    const target = Math.round(n * frac); let o = env.reset(trainSeed(), lv), c = 0;
    while (c < target && i < n) {
      const ea = env.expertAct(); norm.apply(o, nb);
      for (let q = repeatOf(env); q > 0 && i < n; q--) { o2.set(nb, i * OBS_N); a2.set(ea, i * ACT_N); i++; c++; }
      const act = rng.next() < beta ? ea : Array.from(ac.pi.forward(nb));
      const st = env.step(act); o = st.obs;
      if (st.done || st.truncated) { if (st.info.reason) fails[st.info.reason] = (fails[st.info.reason] || 0) + 1; o = env.reset(trainSeed(), lv); }
    }
  }
  const NO = new Float32Array((dsN + i) * OBS_N), NA = new Float32Array((dsN + i) * ACT_N);
  NO.set(dsObs.subarray(0, dsN * OBS_N)); NO.set(o2.subarray(0, i * OBS_N), dsN * OBS_N);
  NA.set(dsAct.subarray(0, dsN * ACT_N)); NA.set(a2.subarray(0, i * ACT_N), dsN * ACT_N);
  dsObs = NO; dsAct = NA; dsN += i;
  const h = ac.bcFit(dsObs, dsAct, { epochs: CFG.daggerEpochs });
  const v = evaluate(ac.pi, norm, 3, CFG.valSeeds, VAL_BASE);
  log(`   DAgger ${r + 1}/${CFG.dagger} β=${beta.toFixed(2)} · 정책 주행 종료 ${JSON.stringify(fails)} · 데이터 ${dsN} · MSE ${h[h.length - 1].toFixed(4)} · 검증 L3 ${pct(v.completion)} ${JSON.stringify(v.reasons)}`);
  bcHist.push(...h);
}
const bcEval = {};
for (const lv of [1, 2, 3]) { bcEval[lv] = evaluate(ac.pi, norm, lv, CFG.evalSeeds); log(`   BC 미세조정 후 L${lv} 블라인드: ${fmt(bcEval[lv])}`); }
const ref = new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));

// ----------------------------------------------------------- 롤아웃 ----
const O = OBS_N, A = ACT_N, P = ac.privN, NE = CFG.envLevels.length, N = NE * CFG.T;
const buf = { obs: new Float32Array(N * O), priv: new Float32Array(Math.max(1, N * P)), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
const bcBuf = { obs: new Float32Array(30000 * O), act: new Float32Array(30000 * A), n: 0, w: 0 };
const envs = CFG.envLevels.map((lv) => { const e = new DrivingEnv(); e.lv = lv; e.bcBuffer = []; e._o = e.reset(trainSeed(), lv); e._int = 0; return e; });
const win = []; // L3 환경의 최근 50 에피소드: 교관 없이 완주했는가
function collect(k) {
  const std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr, nb = new Float32Array(O), nb2 = new Float32Array(O), pv = new Float32Array(PRIV_N);
  let rs = 0;
  envs.forEach((env, e) => {
    env.instructor.k = k;
    for (let t = 0; t < CFG.T; t++) {
      const i = e * CFG.T + t;
      norm.apply(env._o, nb); buf.obs.set(nb, i * O);
      if (P) { env.privileged(pv); buf.priv.set(pv, i * P); }
      const mu = ac.pi.forward(nb), a = [0, 0]; let lp = 0;
      for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
      buf.act.set(a, i * A); buf.logp[i] = lp; buf.muRef.set(ref.forward(nb), i * A);
      buf.val[i] = ac.value(nb, pv);
      const r = env.step(a);
      buf.rew[i] = r.reward; rs += r.reward; buf.done[i] = r.done ? 1 : 0; buf.trunc[i] = r.truncated || t === CFG.T - 1 ? 1 : 0;
      buf.nextVal[i] = r.done ? 0 : ac.value(norm.apply(r.obs, nb2), P ? env.privileged(pv) : null);
      if (r.info.intervened) env._int++;
      if (r.truncated || r.info.reset) {
        if (env.lv === 3) { win.push(r.truncated && env._int === 0 ? 1 : 0); if (win.length > 50) win.shift(); }
        env._o = env.reset(trainSeed(), env.lv); env._int = 0;
      } else env._o = r.obs;
    }
    for (const s of env.bcBuffer) { const w = bcBuf.w; bcBuf.obs.set(norm.apply(s.obs, nb), w * O); bcBuf.act.set(s.act, w * A); bcBuf.w = (w + 1) % 30000; bcBuf.n = Math.min(30000, bcBuf.n + 1); }
    env.bcBuffer.length = 0;
  });
  computeGAE(buf, CFG.gamma, CFG.lam, buf.adv, buf.ret);
  let m = 0, v = 0; for (let i = 0; i < N; i++) m += buf.adv[i]; m /= N; for (let i = 0; i < N; i++) v += (buf.adv[i] - m) ** 2;
  const sd = Math.sqrt(v / N) + 1e-8; for (let i = 0; i < N; i++) buf.adv[i] = (buf.adv[i] - m) / sd;
  // 가치 설명력 (Critic 품질): 1 − Var(ret − val)/Var(ret)
  let mr = 0; for (let i = 0; i < N; i++) mr += buf.ret[i]; mr /= N;
  let vr = 0, ve = 0; for (let i = 0; i < N; i++) { vr += (buf.ret[i] - mr) ** 2; ve += (buf.ret[i] - buf.val[i]) ** 2; }
  return { rew: rs / N, ev: 1 - ve / Math.max(1e-8, vr) };
}

// ---------------------------------------------------------- 챔피언 선택 ----
const snap = () => ({ actor: ac.exportActor(), pi: new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act }))) });
function valScore(pi) {
  const v3 = evaluate(pi, norm, 3, CFG.valSeeds, VAL_BASE), v1 = evaluate(pi, norm, 1, 10, VAL_BASE), v2 = evaluate(pi, norm, 2, 10, VAL_BASE);
  return { score: 2 * v3.completion + v1.completion + v2.completion - 0.5 * (v3.laneErr ?? 1), l3: v3.completion, l1: v1.completion, l2: v2.completion, r3: v3.reasons };
}
let best = { ...snap(), upd: 'BC', ...valScore(ac.pi) };
const showV = (v, u, star) => log(`   검증 ${u}: L3 ${pct(v.l3)} ${JSON.stringify(v.r3)} · L1 ${pct(v.l1)} · L2 ${pct(v.l2)}${star ? '  ★ 챔피언 갱신' : ''}`);
showV(best, 'BC', false);

// --------------------------------------------------------------- PPO ----
log(`2/3) 비대칭 Critic ${CFG.asym ? `ON (관측 ${O} + 특권 ${P})` : 'OFF'} · 웜업 ${CFG.critWarm}회 → PPO ${CFG.updates}회`);
const curve = [];
for (let u = 0; u < CFG.updates; u++) {
  const k = Math.max(0, CFG.k0 * (1 - u / (CFG.updates * CFG.kFrac))), critOnly = u < CFG.critWarm;
  const klBeta = Math.max(CFG.klBetaMin, CFG.klBeta0 * Math.pow(0.95, u));
  const c = collect(k);
  const st = ac.update(buf, { epochs: critOnly ? 8 : CFG.epochs, batch: CFG.batch, clip: CFG.clip, critOnly, klBeta, logStdRef: CFG.logStdRef, bcBeta: CFG.bcBeta * k, bc: bcBuf });
  const wr = win.length ? win.reduce((a, b) => a + b, 0) / win.length : 0;
  curve.push({ u, k: +k.toFixed(2), rew: +c.rew.toFixed(4), ev: +c.ev.toFixed(3), win: +wr.toFixed(2), vf: +st.vf.toFixed(3), kl: +st.kl.toFixed(4) });
  if (u % 5 === 0 || u === CFG.updates - 1)
    log(`   upd ${u}${critOnly ? ' [Critic 웜업]' : ''} κ=${k.toFixed(2)} 보상/스텝 ${c.rew.toFixed(3)} · 가치설명력 ${c.ev.toFixed(2)} · L3 최근50 무개입완주 ${pct(wr)} · V손실 ${st.vf.toFixed(3)} · KL(BC) ${st.kl.toFixed(3)} · σ ${Array.from(ac.logStdArr, (x) => Math.exp(x).toFixed(2)).join('/')} · 교관샘플 ${bcBuf.n}`);
  if (!critOnly && (u % 10 === 9 || u === CFG.updates - 1)) { const v = valScore(ac.pi), take = v.score > best.score; showV(v, `upd ${u}`, take); if (take) best = { ...snap(), upd: u, ...v }; }
}

// ------------------------------------------------------- 4) 블라인드 ----
log(`4) 블라인드 평가 (${CFG.evalSeeds}시드 900000~ · 결정론 μ · 교관/전문가 OFF) · 챔피언 = ${best.upd === 'BC' ? 'L3 BC 미세조정 정책' : 'PPO upd ' + best.upd}`);
const fin = {};
for (const lv of [3, 1, 2]) { fin[lv] = evaluate(best.pi, norm, lv, CFG.evalSeeds); log(`   L${lv}: ${fmt(fin[lv])}`); }
const pass = fin[3].completion >= CFG.gate.l3 && fin[1].ok >= base[1].ok - CFG.gate.retain && fin[2].ok >= base[2].ok - CFG.gate.retain;
log(`5) 통과 기준 L3 완주 ≥ ${pct(CFG.gate.l3)} · L1/L2 퇴보 ≤ ${CFG.gate.retain}시드 → ${pass ? '통과' : '미통과'}`);

const out = {
  ...best.actor, champion: `L3 ${best.upd === 'BC' ? 'BC' : 'PPO upd ' + best.upd}`,
  obsNorm: norm.toJSON(), obs: { frame: FRAME_N, stack: STACK_N, seg: OBS_SEG }, schema: prev.schema,
  trainedAt: new Date().toISOString(), parent: { file: CFG.from, trainedAt: prev.trainedAt, champion: prev.champion }, levels: [1, 2, 3],
  config: CFG, asymmetricCritic: CFG.asym ? { privN: PRIV_N, note: '특권 상태는 학습용 Critic에만 사용. 이 파일에는 Actor만 있음' } : null,
  metrics: { blind: fin, parentBlind: base, expertL3, bcFinetune: bcEval, bcLoss: bcHist, gate: { ...CFG.gate, pass }, evalSeeds: `${EVAL_BASE}..${EVAL_BASE + CFG.evalSeeds - 1}` }, curve,
};
const file = pass ? CFG.out : CFG.candidate;
fs.writeFileSync(file, JSON.stringify(out));
log(`내보내기 ${file} (${(fs.statSync(file).size / 1024).toFixed(0)} KB) · 텐서 ${tf.memory().numTensors}`);
