// ============================================================================
//  P5 실험: L3 학습 중 기존 L2 능력 보존 — 경험 재생 · 정책 증류
//   node scripts/exp-preserve.mjs --arm B|C|D|E --seed N [--upd 60] [--out experiments/oss/P5]
//   학생 = L3 후보(64-64, 구조 고정) · 교사 = 챔피언(고정, 보존) · 학습 환경 = L3만 8개(망각 압력 최대) · klBeta 0(모든 팔 동일)
//   B: PPO만  C: + 경험 재생(교사의 L1·L2 성공 주행 저장분에 MSE)  D: + 정책 증류(학생이 L2에서 방문한 상태에 KL(교사‖학생))  E: C + D
//   보존 손실은 PPO와 별도 최적화 단계(ActorCritic.auxStep). 재생·증류 데이터는 PPO 버퍼에 들어가지 않는다.
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import path from 'node:path';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { ActorCritic, JSPolicy, computeGAE, policyFromJSON } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';
import { evalSuite, fmtRow, LEVEL_NAME } from './lib/evalSuite.mjs';
import { AdaptiveCurriculum } from '../src/scenarios/curriculum.js';
import { nextSignal } from '../src/agents/expert.js';

await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
// F = E + 실패 기반 DAgger · G = F + 커리큘럼 · H = G + PPO KL 앵커 0.1 · S = G에서 PPO 업데이트 제거(지도 학습만)
const ARM = sArg('arm', 'B'), FD = ['F', 'G', 'H', 'S'].includes(ARM), CURR = ['G', 'H', 'S'].includes(ARM), NOPPO = ARM === 'S', SEED = Number(sArg('seed', 1)), U = Number(sArg('upd', 60)), OUT = path.join(sArg('out', 'experiments/oss/P5'), `${ARM}-seed${SEED}`);
const CFG = { arm: ARM, seed: SEED, updates: U, student: 'public/models/ppo-l3-candidate.json', teacher: 'public/models/ppo-champion.json', envLevels: [3, 3, 3, 3, 3, 3, 3, 3], T: 256, epochs: 6, critWarm: 5, klBeta: ARM === 'H' ? 0.1 : 0, logStdRef: -1.6,
  replay: { episodesPerLevel: 24, coef: 1.0 }, fdagger: { every: 5, steps: 8192, window: 45, cap: 20000, perCatFrac: 0.35, coef: 1.0 }, curriculum: { envs: 2, retainFrac: 0 }, distill: { steps: 512, coef: 1.0 }, auxStepsPerUpdate: 24, auxBatch: 256 };
fs.mkdirSync(OUT, { recursive: true }); fs.writeFileSync(path.join(OUT, 'config.json'), JSON.stringify(CFG, null, 1));
const T0 = Date.now(), log = (...a) => console.log(`[${ARM} s${SEED} ${((Date.now() - T0) / 60000).toFixed(1)}분]`, ...a);
const rng = new RNG(70000 + SEED), trainSeed = () => 1 + rng.int(800000);
const stuJ = JSON.parse(fs.readFileSync(CFG.student, 'utf8')), teaJ = JSON.parse(fs.readFileSync(CFG.teacher, 'utf8'));
const norm = ObsNorm.fromJSON(stuJ.obsNorm), teacher = policyFromJSON(teaJ), teaLogStd = teaJ.logStd;
if (JSON.stringify(stuJ.obsNorm) !== JSON.stringify(teaJ.obsNorm)) log('경고: 교사·학생 ObsNorm이 다름 → 교사 입력은 교사 정규화로 계산');
const tnorm = ObsNorm.fromJSON(teaJ.obsNorm);
const ac = new ActorCritic(OBS_N, ACT_N, { seed: SEED, logStd0: CFG.logStdRef }); ac.loadActor(stuJ);
const start = new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act }))), flat = (pi) => Float32Array.from(pi.layers.flatMap((l) => [...l.W, ...l.b])), w0 = flat(ac.pi);
const nb = new Float32Array(OBS_N), tb = new Float32Array(OBS_N);

// ---- 경험 재생 데이터: 교사(결정론 μ)의 L1·L2 성공 주행만 (관측·교사 행동 분포·차량 상태·도로 유형·성공 여부)
let replay = null;
if (ARM === 'C' || ARM === 'E' || FD) {
  const obs = [], mu = [], meta = { kept: 0, dropped: 0, byLevel: {} }; const env = new DrivingEnv();
  for (const lv of [1, 2]) for (let e = 0; e < CFG.replay.episodesPerLevel; e++) {
    const seed = trainSeed(); let o = env.reset(seed, lv), r; const O = [], M = [], S = [];
    do { const a = teacher.forward(tnorm.apply(o, tb)); O.push(norm.apply(o, new Float32Array(OBS_N))); M.push([a[0], a[1]]); S.push({ v: env.ego.v, steer: env.ego.steerAngle }); r = env.step([a[0], a[1]]); o = r.obs; } while (!r.done && !r.truncated);
    if (r.info.reason) { meta.dropped++; continue; }   // 성공 주행만 보관
    meta.kept++; meta.byLevel[lv] = (meta.byLevel[lv] || 0) + O.length;
    for (let i = 0; i < O.length; i++) { obs.push(O[i]); mu.push(M[i]); }
  }
  replay = { n: obs.length, obs, mu, meta: { ...meta, teacher: CFG.teacher, teacherLogStd: teaLogStd, fields: ['obs(정규화)', 'teacherMu', 'teacherLogStd', 'level', 'success'] } };
  fs.writeFileSync(path.join(OUT, 'replay-meta.json'), JSON.stringify(replay.meta, null, 1));
  log(`경험 재생: 교사 성공 주행 ${meta.kept}개(실패 ${meta.dropped} 제외) · ${replay.n}표본 ${JSON.stringify(meta.byLevel)}`);
}
function auxBatch(src, n) { const X = new Float32Array(n * OBS_N), M = new Float32Array(n * ACT_N); for (let k = 0; k < n; k++) { const i = rng.int(src.n); X.set(src.obs[i], k * OBS_N); M.set(src.mu[i], k * ACT_N); } return { X, M }; }
// ---- 정책 증류용: 학생이 L2를 직접 주행(결정론 μ)하며 방문한 상태에 교사 분포 레이블
const distEnv = new DrivingEnv(); let distObs = distEnv.reset(trainSeed(), 2);
function collectDistill() {
  const obs = [], mu = [];
  for (let t = 0; t < CFG.distill.steps; t++) {
    const x = norm.apply(distObs, new Float32Array(OBS_N)), a = ac.pi.forward(x), te = teacher.forward(tnorm.apply(distObs, tb));
    obs.push(x); mu.push([te[0], te[1]]);
    const r = distEnv.step([a[0], a[1]]); distObs = r.done || r.truncated ? distEnv.reset(trainSeed(), 2) : r.obs;
  }
  return { n: obs.length, obs, mu };
}

// ---- 실패 기반 DAgger: 학생 단독 주행(결정론 μ) → 실패 직전 3초 창에 전문가 레이블 (학습 데이터 전용, 행동 결정에는 미사용)
const fbuf = { obs: [], mu: [], meta: [], n: 0, seen: new Set(), byCat: {}, dup: 0, capDrop: 0 };
function failCtx(env, wasConn, sinceTurn) {
  if (wasConn) return 'turn_path'; if (sinceTurn < 4) return 'after_turn'; if (env.nav && env.nav.turnCmd !== 0) return 'turn_cmd';
  const ns = env.nav ? nextSignal(env.world, env.ego) : null; if (ns && ns.stopDist < 30 && ns.stopDist > -6) return ns.state === 'green' ? 'approach_green' : 'approach_red';
  return 'general';
}
const curr = CURR || FD ? new AdaptiveCurriculum({ seed: 300 + SEED, retainFrac: 0 }) : null;
function collectFailures(steps) {
  const env = new DrivingEnv(); let made = 0, fails = 0;
  const start = () => { if (CURR && rng.next() < 0.5) { const t = curr.next(); env.task = t; return env.resetScenario(t.spec); } env.task = { kind: 'level', level: 3 }; return env.reset(trainSeed(), 3); };
  let o = start(), ring = [], wasConn = false, sinceTurn = 99;
  while (made < steps) {
    const x = norm.apply(o, new Float32Array(OBS_N)), a = ac.pi.forward(x), ea = env.expertAct();
    ring.push({ x, ea, ai: [a[0], a[1]], t: env.t }); if (ring.length > CFG.fdagger.window) ring.shift();
    const r = env.step([a[0], a[1]]); o = r.obs; made++;
    const conn = env.world.network.isConnector(env.ego.route.path); if (wasConn && !conn) sinceTurn = 0; else sinceTurn += 1 / 15; wasConn = conn;
    if (r.done || r.truncated) {
      if (r.info.reason) {
        fails++; const cat = `${r.info.reason}@${failCtx(env, wasConn, sinceTurn)}`, id = env.spec ? env.spec.id : `L3-${env.seed}`;
        for (const s of ring) {
          const key = Array.from(s.x.subarray(0, 45), (v) => Math.round(v * 10)).join(',');
          if (fbuf.seen.has(key)) { fbuf.dup++; continue; }
          if ((fbuf.byCat[cat] || 0) >= CFG.fdagger.cap * CFG.fdagger.perCatFrac) { fbuf.capDrop++; continue; }   // 한 상황 유형이 버퍼를 독점하지 않게
          fbuf.seen.add(key); fbuf.obs.push(s.x); fbuf.mu.push(s.ea); fbuf.byCat[cat] = (fbuf.byCat[cat] || 0) + 1;
          fbuf.meta.push({ scenario: id, seed: env.seed, failT: +env.t.toFixed(2), t: +s.t.toFixed(2), ai: s.ai.map((v) => +v.toFixed(3)), expert: s.ea.map((v) => +v.toFixed(3)), teacher: CFG.teacher, cat });
          if (fbuf.obs.length > CFG.fdagger.cap) { const m = fbuf.meta.shift(); fbuf.obs.shift(); fbuf.mu.shift(); fbuf.byCat[m.cat]--; }
        }
        fbuf.n = fbuf.obs.length;
      }
      if (env.task && env.task.kind === 'scenario') curr.report(env.task, !r.info.reason);
      o = start(); ring = []; wasConn = false; sinceTurn = 99;
    }
  }
  return fails;
}

// ---- PPO (L3만)
const P = CFG, O = OBS_N, A = ACT_N, NE = P.envLevels.length, N = NE * P.T;
const B = { obs: new Float32Array(N * O), act: new Float32Array(N * A), muRef: new Float32Array(N * A), logp: new Float32Array(N), rew: new Float32Array(N), val: new Float32Array(N), nextVal: new Float32Array(N), done: new Uint8Array(N), trunc: new Uint8Array(N), adv: new Float32Array(N), ret: new Float32Array(N), n: N };
const resetEnv = (e) => { if (e.curr) { e.task = curr.next(); return e.resetScenario(e.task.spec); } return e.reset(trainSeed(), e.lv); };
const envs = P.envLevels.map((lv, k) => { const e = new DrivingEnv(); e.lv = lv; e.curr = CURR && k >= P.envLevels.length - CFG.curriculum.envs; e._o = resetEnv(e); return e; }), nb2 = new Float32Array(O), curve = [];
for (let u = 0; u < U; u++) {
  const std = Array.from(ac.logStdArr, Math.exp), ls = ac.logStdArr; let rs = 0, fails = 0, eps = 0;
  envs.forEach((e, k) => { for (let t = 0; t < P.T; t++) {
    const i = k * P.T + t; norm.apply(e._o, nb); B.obs.set(nb, i * O);
    const mu = ac.pi.forward(nb), a = [0, 0]; let lp = 0;
    for (let d = 0; d < A; d++) { const z = rng.gauss(); a[d] = mu[d] + std[d] * z; lp += -0.5 * z * z - ls[d] - 0.5 * Math.log(2 * Math.PI); }
    B.act.set(a, i * A); B.logp[i] = lp; B.muRef.set(start.forward(nb), i * A); B.val[i] = ac.value(nb);
    const r = e.step(a); rs += r.reward; B.rew[i] = r.reward; B.done[i] = r.done ? 1 : 0; B.trunc[i] = r.truncated || t === P.T - 1 ? 1 : 0;
    B.nextVal[i] = r.done ? 0 : ac.value(norm.apply(r.obs, nb2));
    if (r.done || r.truncated) { eps++; if (r.info.reason) fails++; if (e.curr && e.task) curr.report(e.task, !r.info.reason); e._o = resetEnv(e); } else e._o = r.obs;
  } });
  computeGAE(B, 0.99, 0.95, B.adv, B.ret);
  let m = 0, v = 0; for (let i = 0; i < N; i++) m += B.adv[i]; m /= N; for (let i = 0; i < N; i++) v += (B.adv[i] - m) ** 2; const sd = Math.sqrt(v / N) + 1e-8; for (let i = 0; i < N; i++) B.adv[i] = (B.adv[i] - m) / sd;
  // S: PPO 업데이트 없음(Critic만 갱신해 로그 형식 유지) — 같은 롤아웃·보존·실패 DAgger 예산에서 PPO의 기여를 분리
  const critOnly = u < P.critWarm || NOPPO, st = ac.update(B, { epochs: u < P.critWarm ? 8 : P.epochs, critOnly, klBeta: P.klBeta, logStdRef: P.logStdRef });
  let auxR = 0, auxD = 0;
  if (u >= P.critWarm) {
    const dist = ARM === 'D' || ARM === 'E' || FD ? collectDistill() : null;
    if (FD && (u - P.critWarm) % CFG.fdagger.every === 0) { const nf = collectFailures(CFG.fdagger.steps); log(`실패 기반 DAgger: 실패 ${nf}회 · 버퍼 ${fbuf.n} · 중복 제외 ${fbuf.dup} · 유형 상한 제외 ${fbuf.capDrop}`); }
    let auxF = 0;
    for (let k = 0; k < P.auxStepsPerUpdate; k++) {
      if (FD && fbuf.n >= 256) { const b = auxBatch(fbuf, P.auxBatch); auxF += ac.auxStep(b.X, b.M, { mode: 'mse', coef: CFG.fdagger.coef }); }
      if (replay) { const b = auxBatch(replay, P.auxBatch); auxR += ac.auxStep(b.X, b.M, { mode: 'mse', coef: P.replay.coef }); }
      if (dist) { const b = auxBatch(dist, P.auxBatch); auxD += ac.auxStep(b.X, b.M, { mode: 'kl', logStdT: teaLogStd, coef: P.distill.coef }); }
    }
    ac.afterAux();
  }
  curve.push({ u, rew: +(rs / N).toFixed(4), fails, eps, vf: +st.vf.toFixed(3), replay: +(auxR / P.auxStepsPerUpdate).toFixed(4), distill: +(auxD / P.auxStepsPerUpdate).toFixed(4) });
  if (u % 10 === 9) log(`PPO ${u + 1}/${U} · 보상/스텝 ${(rs / N).toFixed(3)} · 실패 ${fails}/${eps} · 재생 MSE ${(auxR / P.auxStepsPerUpdate).toFixed(4)} · 증류 KL ${(auxD / P.auxStepsPerUpdate).toFixed(4)}`);
}
const wDelta = (() => { const a = flat(ac.pi); let d = 0, n = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - w0[i]) ** 2; n += w0[i] ** 2; } return Math.sqrt(d / n); })();
fs.writeFileSync(path.join(OUT, 'model.json'), JSON.stringify({ ...ac.exportActor(), obsNorm: stuJ.obsNorm, obs: stuJ.obs, schema: stuJ.schema, champion: `P5 arm ${ARM} seed ${SEED}`, trainedAt: new Date().toISOString(), config: CFG }));
const ev = evalSuite(ac.pi, norm, [3, 5, 1, 2], 50);
for (const lv of [3, 5, 1, 2]) log(`${LEVEL_NAME[lv]}: ${fmtRow(ev[lv])}`);
if (FD) fs.writeFileSync(path.join(OUT, 'failure-buffer-meta.json'), JSON.stringify({ n: fbuf.n, byCat: fbuf.byCat, duplicatesSkipped: fbuf.dup, capSkipped: fbuf.capDrop, sample: fbuf.meta.slice(0, 200) }, null, 1));
fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify({ arm: ARM, seed: SEED, weightDelta: wDelta, curve, eval: ev, curriculum: curr ? curr.summary() : null, failureBuffer: FD ? { n: fbuf.n, byCat: fbuf.byCat } : null, minutes: (Date.now() - T0) / 60000 }, null, 1));
log(`완료 · 출발점 대비 가중치 변화 ${wDelta.toFixed(4)}`);
