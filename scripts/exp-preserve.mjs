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
import { nextSignal, expertAction } from '../src/agents/expert.js';
import { pedalsToAccelNorm } from '../src/rl/env.js';
import { lightDecisionR1 } from './lib/yellowRule.mjs';
import { Recorder, PathMeter, buildProbe, probeActionDelta, actorFlat } from './lib/instrument.mjs';

await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
// F = E + 실패 기반 DAgger · G = F + 커리큘럼 · H = G + PPO KL 앵커 0.1 · S = G에서 PPO 업데이트 제거(지도 학습만)
// K = 1·2·3 결합: F + (1) 실패:정상 1:1 + (2) 급정거·끼어들기 전문가 시범 BC 선학습 + (3) 재생·증류 + KL 앵커 0.1
// L = K와 같되 정상 주행 버퍼의 레이블을 전문가 대신 출발 학생(L3 후보) μ로 (원인 분리용)
// M = L + 단계 0 자기 증류 보강(적신호 정지 16k · L2 16k · L3 16k · L1 4k; 전문가 레이블은 급정거·끼어들기에만)
// N = 전문가 레이블은 실패 창에만: 단계 0·위험 시범·챔피언 재생/증류 없음, 자기 증류 보존 손실 + 실패 DAgger(1:1 자기 정상) + KL 앵커
const ARM = sArg('arm', 'B'), FD = ['F', 'G', 'H', 'S', 'K', 'L', 'M', 'N'].includes(ARM), KMIX = ['K', 'L', 'M', 'N'].includes(ARM), SELFN = ['L', 'M', 'N'].includes(ARM), NSELF = ARM === 'N', CURR = ['G', 'H', 'S'].includes(ARM), NOPPO = ARM === 'S', SEED = Number(sArg('seed', 1)), U = Number(sArg('upd', 60)), OUT = path.join(sArg('out', 'experiments/oss/P5'), `${ARM}-seed${SEED}`);
const CFG = { arm: ARM, seed: SEED, updates: U, student: 'public/models/ppo-l3-candidate.json', teacher: 'public/models/ppo-champion.json', envLevels: [3, 3, 3, 3, 3, 3, 3, 3], T: 256, epochs: 6, critWarm: 5, klBeta: ['H', 'K', 'L', 'M', 'N'].includes(ARM) ? 0.1 : 0, hid: Number(sArg('hid', 64)),
  k: { normalCap: 20000, normalEvery: 3, laneDemo: 8000, riskDemo: 16000, retainDemo: 32000, bcEpochs: 3, lrBC: 5e-4, riskAux: 64 }, logStdRef: -1.6,
  replay: { episodesPerLevel: 24, coef: 1.0 }, fdagger: { every: 5, steps: 8192, window: 45, cap: 20000, perCatFrac: 0.35, coef: 1.0 }, curriculum: { envs: 2, retainFrac: 0 }, distill: { steps: 512, coef: 1.0 }, auxStepsPerUpdate: 24, auxBatch: 256 };
fs.mkdirSync(OUT, { recursive: true }); fs.writeFileSync(path.join(OUT, 'config.json'), JSON.stringify(CFG, null, 1));
const T0 = Date.now(), log = (...a) => console.log(`[${ARM} s${SEED} ${((Date.now() - T0) / 60000).toFixed(1)}분]`, ...a);
// P10 계측(선택): --instrument experiments/oss/P10/<dir> 일 때만 활성. 난수(rng)를 쓰지 않으며, 끄면 기존 경로와 완전히 같다.
// P13: --yellowLabel R1 이면 전문가 '레이블 값'만 후보 황색 규칙으로 계산(운전 행동은 기존 env.expertAct). 없으면 기존 경로 그대로
const YLABEL = sArg('yellowLabel', null); if (YLABEL && YLABEL !== 'R1') throw new Error('--yellowLabel 은 R1만 지원');
const YL = { diff: 0, n: 0 };
const labelAct = (env, ea) => { if (!YLABEL) return ea; const ex = expertAction(env.world, env.ego, { lightDecision: lightDecisionR1(env.world) }), lab = [ex.steer, pedalsToAccelNorm(ex.throttle, ex.brake, env.ego.v)]; YL.n++; if (lab[0] !== ea[0] || lab[1] !== ea[1]) YL.diff++; return lab; };
if (YLABEL) { CFG.yellowLabel = YLABEL; fs.writeFileSync(path.join(OUT, 'config.json'), JSON.stringify(CFG, null, 1)); }
const INST_DIR = sArg('instrument', null), INST_EVERY = Number(sArg('instEvery', 10));
const INSTR = INST_DIR ? new Recorder(INST_DIR, { script: 'exp-preserve.mjs', arm: ARM, seed: SEED, updates: U, argv: process.argv.slice(2), periodicEvery: INST_EVERY }) : null;
const rng = new RNG(70000 + SEED), trainSeed = () => { const s = 1 + rng.int(800000); if (INSTR) INSTR.trackSeed(s); return s; };
// 노출량 집계 보조: 버퍼에 출처 태그(src.tag)·표본별 레벨(src.lvOf(i))을 붙인다 (계측 시에만 의미, 학습 계산과 무관)
const tagBuf = (b, tag, lvOf) => { if (b) { b.tag = tag; b.lvOf = lvOf; } return b; };
const stuJ = JSON.parse(fs.readFileSync(CFG.student, 'utf8')), teaJ = JSON.parse(fs.readFileSync(CFG.teacher, 'utf8'));
const norm = ObsNorm.fromJSON(stuJ.obsNorm), teacher = policyFromJSON(teaJ), teaLogStd = teaJ.logStd;
if (JSON.stringify(stuJ.obsNorm) !== JSON.stringify(teaJ.obsNorm)) log('경고: 교사·학생 ObsNorm이 다름 → 교사 입력은 교사 정규화로 계산');
const tnorm = ObsNorm.fromJSON(teaJ.obsNorm);
// hid 256: 64 가중치를 옮길 수 없으므로 새 256 망을 만들고 단계 0에서 L3 후보(64)를 자기 증류로 옮겨 담는다
const BIG = CFG.hid !== 64;
if (BIG) Object.assign(CFG.k, { retainDemo: 120000, bcEpochs: 10, lrBC: 1e-3 });
const ac = new ActorCritic(OBS_N, ACT_N, { seed: SEED, logStd0: CFG.logStdRef, lrBC: CFG.k.lrBC, hid: CFG.hid });
const stuPi = policyFromJSON(stuJ);
if (!BIG) ac.loadActor(stuJ); else { ac.logStd.assign(tf.tensor1d(Float32Array.from(stuJ.logStd))); ac.sync(); }
// 계측: 기준 = 학습 직전 가중치(L3 후보), 탐침 = L3 후보가 모니터 시드(850000~) L2·L3를 결정론 주행한 상태
let METER = null, PROBE = null;
const snapPi = () => new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act })));
if (INSTR) { PROBE = buildProbe(stuPi, norm); METER = new PathMeter(ac, PROBE, actorFlat(ac), { probeEvery: 4 }); ac.hooks = METER.hooks; INSTR.manifest.probe = { n: PROBE.n, levels: [2, 3], seeds: 'monitor 850000..850002', policy: CFG.student }; }
// ---- K 단계 0: 위험 시나리오(급정거·끼어들기) 전문가 시범 + 기존 L1·L2·L3 시범을 섞어 BC 선학습 (전문가는 데이터 생성에만)
let riskBuf = null, nbuf = null, selfBuf = null;
if (KMIX) {
  const { generateScenario } = await import('../src/scenarios/generator.js');
  // label: 'expert' = 전문가 행동 / 'self' = 출발 학생(L3 후보)의 μ (자기 증류: 기존 L3 능력 보존용)
  const selfPi = stuPi;   // 출발 학생 = L3 후보(64) — 256에서도 같은 정책을 레이블로 사용
  const demo = (n, make, dart = true, label = 'expert') => {
    const obs = [], mu = [], env = new DrivingEnv(); let o = make(env), nS = 0, nA = 0;
    while (obs.length < n) {
      const x = norm.apply(o, new Float32Array(OBS_N)), ea = env.expertAct(); obs.push(x);
      if (label === 'self') { const a = selfPi.forward(x); mu.push([a[0], a[1]]); } else mu.push(labelAct(env, ea));
      if (dart) { nS = 0.8 * nS + 0.6 * 0.08 * rng.gauss(); nA = 0.8 * nA + 0.6 * 0.15 * rng.gauss(); }
      const r = env.step(dart ? [ea[0] + nS, ea[1] + nA] : ea); o = r.obs; if (r.done || r.truncated) o = make(env);
    }
    return { n: obs.length, obs, mu };
  };
  const scen = (types) => (env) => env.resetScenario(generateScenario(types[rng.int(types.length)], trainSeed(), 0.2 + 0.7 * rng.next()));
  const lvl = (mix) => (env) => { const u = rng.next(); let acc = 0; for (const [lv, f] of mix) { acc += f; if (u < acc) return env.reset(trainSeed(), lv); } return env.reset(trainSeed(), mix[mix.length - 1][0]); };
  riskBuf = tagBuf(NSELF ? null : demo(CFG.k.riskDemo, scen(['lead_hard_brake', 'cut_in'])), 'risk', () => 'scenario:hardbrake/cutin');
  let retain;
  if (ARM === 'M' || NSELF) {
    // 자기 증류 보강: 적신호 정지 시나리오 · L2 정상 주행 비율 상향
    const parts = [demo(16000, scen(['red_stop']), true, 'self'), demo(16000, lvl([[2, 1]]), true, 'self'), demo(16000, lvl([[3, 1]]), true, 'self'), demo(4000, lvl([[1, 1]]), true, 'self')];
    retain = { obs: parts.flatMap((p) => p.obs), mu: parts.flatMap((p) => p.mu) }; retain.n = retain.obs.length;
    const cuts = [[16000, 'scenario:red_stop'], [32000, 'L2'], [48000, 'L3'], [Infinity, 'L1']]; tagBuf(retain, 'self', (i) => cuts.find(([c]) => i < c)[1]);
  } else retain = tagBuf(demo(CFG.k.retainDemo, lvl([[3, 0.7], [1, 0.15], [2, 0.15]]), true, 'self'), 'self', () => 'L1/L2/L3 mix');   // (주석) K/L: 1차 시도 전문가 레이블은 L3 22 → 8% 퇴행 → 자기 증류 레이블   // 1차 시도(전문가 레이블)는 L3 22 → 8%로 퇴행 → 자기 증류 레이블로 변경
  const laneDemo = demo(CFG.k.laneDemo, scen(['lane_keep', 'curve']));
  nbuf = { obs: [...laneDemo.obs], mu: SELFN ? laneDemo.obs.map((x) => Array.from(stuPi.forward(x))) : [...laneDemo.mu], n: laneDemo.n };
  if (INSTR) { nbuf.lv = laneDemo.obs.map(() => 'scenario:lane_keep/curve'); tagBuf(nbuf, 'normal', (i) => nbuf.lv[i]); }   // 정상 주행 버퍼(차선 유지·곡선 전문가 시범으로 시작)
  if (NSELF) {
    selfBuf = retain;   // BC 선학습 없이 PPO 중 보존 손실로만 사용 (출발 정책 = L3 후보 그대로)
    log(`N: 단계 0 없음 · 자기 증류 보존 버퍼 ${selfBuf.n}(적신호 정지·L2·L3·L1, L3 후보 μ) · 정상 버퍼 시작 ${nbuf.n}(차선 유지·곡선, L3 후보 μ)`);
  } else {
  const all = [riskBuf, retain], NB = all.reduce((a, b) => a + b.n, 0), X = new Float32Array(NB * OBS_N), Y = new Float32Array(NB * ACT_N);
  let q = 0; for (const b of all) for (let i = 0; i < b.n; i++, q++) { X.set(b.obs[i], q * OBS_N); Y.set(b.mu[i], q * ACT_N); }
  const h = ac.bcFit(X, Y, { epochs: CFG.k.bcEpochs });
  if (INSTR) for (const b of all) { const c = {}; for (let i = 0; i < b.n; i++) { const l = b.lvOf(i); c[l] = (c[l] || 0) + 1; } for (const [l, n] of Object.entries(c)) INSTR.expose('stage0_bc:' + b.tag, l, n * CFG.k.bcEpochs); }
  log(`K 단계 0: 위험 시범(전문가) ${riskBuf.n} + L1·L2·L3 상태(출발 학생 μ, 자기 증류) ${retain.n} BC ${CFG.k.bcEpochs} epoch · MSE ${h[h.length - 1].toFixed(4)} · 정상 버퍼 시작 ${nbuf.n}(차선 유지·곡선)`);
  }
}
const start = new JSPolicy(ac.pi.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice(), act: l.act }))), flat = (pi) => Float32Array.from(pi.layers.flatMap((l) => [...l.W, ...l.b])), w0 = flat(ac.pi);
const nb = new Float32Array(OBS_N), tb = new Float32Array(OBS_N);

// ---- 경험 재생 데이터: 교사(결정론 μ)의 L1·L2 성공 주행만 (관측·교사 행동 분포·차량 상태·도로 유형·성공 여부)
let replay = null;
if ((ARM === 'C' || ARM === 'E' || FD) && !NSELF) {
  const obs = [], mu = [], meta = { kept: 0, dropped: 0, byLevel: {} }; const env = new DrivingEnv();
  for (const lv of [1, 2]) for (let e = 0; e < CFG.replay.episodesPerLevel; e++) {
    const seed = trainSeed(); let o = env.reset(seed, lv), r; const O = [], M = [], S = [];
    do { const a = teacher.forward(tnorm.apply(o, tb)); O.push(norm.apply(o, new Float32Array(OBS_N))); M.push([a[0], a[1]]); S.push({ v: env.ego.v, steer: env.ego.steerAngle }); r = env.step([a[0], a[1]]); o = r.obs; } while (!r.done && !r.truncated);
    if (r.info.reason) { meta.dropped++; continue; }   // 성공 주행만 보관
    meta.kept++; meta.byLevel[lv] = (meta.byLevel[lv] || 0) + O.length;
    for (let i = 0; i < O.length; i++) { obs.push(O[i]); mu.push(M[i]); }
  }
  const nL1 = meta.byLevel[1] || 0;
  replay = { n: obs.length, obs, mu, tag: 'replay', lvOf: (i) => (i < nL1 ? 'L1' : 'L2'), meta: { ...meta, teacher: CFG.teacher, teacherLogStd: teaLogStd, fields: ['obs(정규화)', 'teacherMu', 'teacherLogStd', 'level', 'success'] } };
  fs.writeFileSync(path.join(OUT, 'replay-meta.json'), JSON.stringify(replay.meta, null, 1));
  log(`경험 재생: 교사 성공 주행 ${meta.kept}개(실패 ${meta.dropped} 제외) · ${replay.n}표본 ${JSON.stringify(meta.byLevel)}`);
}
function auxBatch(src, n) { const X = new Float32Array(n * OBS_N), M = new Float32Array(n * ACT_N); for (let k = 0; k < n; k++) { const i = rng.int(src.n); X.set(src.obs[i], k * OBS_N); M.set(src.mu[i], k * ACT_N); if (INSTR) INSTR.expose(src.tag || '?', src.lvOf ? src.lvOf(i) : '?'); } return { X, M }; }
// ---- 정책 증류용: 학생이 L2를 직접 주행(결정론 μ)하며 방문한 상태에 교사 분포 레이블
const distEnv = new DrivingEnv(); let distObs = distEnv.reset(trainSeed(), 2);
function collectDistill() {
  const obs = [], mu = [];
  for (let t = 0; t < CFG.distill.steps; t++) {
    const x = norm.apply(distObs, new Float32Array(OBS_N)), a = ac.pi.forward(x), te = teacher.forward(tnorm.apply(distObs, tb));
    obs.push(x); mu.push([te[0], te[1]]);
    const r = distEnv.step([a[0], a[1]]); distObs = r.done || r.truncated ? distEnv.reset(trainSeed(), 2) : r.obs;
  }
  return { n: obs.length, obs, mu, tag: 'distill', lvOf: () => 'L2(student-visited)' };
}

// ---- 실패 기반 DAgger: 학생 단독 주행(결정론 μ) → 실패 직전 3초 창에 전문가 레이블 (학습 데이터 전용, 행동 결정에는 미사용)
const fRounds = [];
const fbuf = { obs: [], mu: [], meta: [], n: 0, seen: new Set(), byCat: {}, dup: 0, capDrop: 0, tag: 'failure' };
fbuf.lvOf = (i) => { const m = fbuf.meta[i]; return (String(m.scenario).startsWith('L3-') ? 'L3' : 'scenario') + ':' + m.cat; };
function failCtx(env, wasConn, sinceTurn) {
  if (wasConn) return 'turn_path'; if (sinceTurn < 4) return 'after_turn'; if (env.nav && env.nav.turnCmd !== 0) return 'turn_cmd';
  const ns = env.nav ? nextSignal(env.world, env.ego) : null; if (ns && ns.stopDist < 30 && ns.stopDist > -6) return ns.state === 'green' ? 'approach_green' : 'approach_red';
  return 'general';
}
const curr = CURR || FD ? new AdaptiveCurriculum({ seed: 300 + SEED, retainFrac: 0 }) : null;
function pushNormal(smp, lvTag) { nbuf.obs.push(smp.x); nbuf.mu.push(SELFN ? Array.from(stuPi.forward(smp.x)) : smp.ea); if (nbuf.lv) nbuf.lv.push(lvTag); if (nbuf.obs.length > CFG.k.normalCap) { nbuf.obs.shift(); nbuf.mu.shift(); if (nbuf.lv) nbuf.lv.shift(); } nbuf.n = nbuf.obs.length; }
const envTag = (env) => (env.task && env.task.kind === 'scenario' ? 'scenario:' + (env.spec ? env.spec.type || env.spec.id : '?') : 'L3');
function collectFailures(steps) {
  const env = new DrivingEnv(); let made = 0, fails = 0;
  const start = () => { if (CURR && rng.next() < 0.5) { const t = curr.next(); env.task = t; return env.resetScenario(t.spec); } env.task = { kind: 'level', level: 3 }; return env.reset(trainSeed(), 3); };
  let o = start(), ring = [], wasConn = false, sinceTurn = 99;
  while (made < steps) {
    const x = norm.apply(o, new Float32Array(OBS_N)), a = ac.pi.forward(x), ea = labelAct(env, env.expertAct());
    ring.push({ x, ea, ai: [a[0], a[1]], t: env.t });
    if (ring.length > CFG.fdagger.window) { const old = ring.shift(); if (nbuf && made % CFG.k.normalEvery === 0) pushNormal(old, envTag(env)); }   // 실패 3초 전보다 앞선 상태 = 정상 주행
    const r = env.step([a[0], a[1]]); o = r.obs; made++;
    const conn = env.world.network.isConnector(env.ego.route.path); if (wasConn && !conn) sinceTurn = 0; else sinceTurn += 1 / 15; wasConn = conn;
    if (r.done || r.truncated) {
      if (r.info.reason) {
        fails++; if (r.info.reason === 'redlight') fbuf.redEvents = (fbuf.redEvents || 0) + 1; const cat = `${r.info.reason}@${failCtx(env, wasConn, sinceTurn)}`, id = env.spec ? env.spec.id : `L3-${env.seed}`;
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
      else if (nbuf) for (const s of ring) pushNormal(s, envTag(env));   // 실패 없이 끝난 구간의 나머지도 정상 주행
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
// 계측: 학습 시작 전 기준 평가(모니터 시드) + 업데이트별 기록
const instEval = (u) => { const row = INSTR.periodicEval(u, ac.pi, norm); INSTR.checkpoint(u, { ...ac.exportActor(), obsNorm: stuJ.obsNorm, obs: stuJ.obs, schema: stuJ.schema, champion: `P10 diag ${ARM} s${SEED} u${u}`, diagnosticOnly: true }); return row; };
if (INSTR) { instEval(-1); INSTR.manifest.stage0Paths = METER.takeWindow(); }   // 단계 0(BC 선학습) 구간 경로 통계는 manifest에 따로 보존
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
  const pi0 = INSTR ? snapPi() : null; if (INSTR) INSTR.expose('ppo_rollout', P.envLevels.some((l) => l !== 3) ? 'mixed' : 'L3', N);
  const critOnly = u < P.critWarm || NOPPO, st = ac.update(B, { epochs: u < P.critWarm ? 8 : P.epochs, critOnly, klBeta: P.klBeta, logStdRef: P.logStdRef });
  let auxR = 0, auxD = 0, auxF = 0; const pi1 = INSTR ? snapPi() : null;   // auxF: 계측 기록(블록 밖)에서도 참조 — P13 Phase 1에서 범위 오류 수정
  if (u >= P.critWarm) {
    const dist = (ARM === 'D' || ARM === 'E' || FD) && !NSELF ? collectDistill() : null;
    if (FD && (u - P.critWarm) % CFG.fdagger.every === 0) { const nf = collectFailures(CFG.fdagger.steps); const red = Object.entries(fbuf.byCat).filter(([k]) => k.startsWith('redlight')).reduce((a, [, v]) => a + v, 0); fRounds.push({ u, fails: nf, buffer: fbuf.n, redWindows: red, redEvents: fbuf.redEvents || 0 }); log(`실패 기반 DAgger: 적신호 위반 창 ${red}(누적 사건 ${fbuf.redEvents || 0}) · 실패 ${nf}회 · 버퍼 ${fbuf.n} · 중복 제외 ${fbuf.dup} · 유형 상한 제외 ${fbuf.capDrop}`); }
    for (let k = 0; k < P.auxStepsPerUpdate; k++) {
      if (KMIX && fbuf.n >= 128) {
        // 실패 : 정상 = 1 : 1 한 배치 (128 + 128)
        const a1 = auxBatch(fbuf, P.auxBatch / 2), a2 = auxBatch(nbuf, P.auxBatch / 2), X = new Float32Array(P.auxBatch * OBS_N), M = new Float32Array(P.auxBatch * ACT_N);
        X.set(a1.X); X.set(a2.X, a1.X.length); M.set(a1.M); M.set(a2.M, a1.M.length);
        auxF += ac.auxStep(X, M, { mode: 'mse', coef: CFG.fdagger.coef, tag: 'failure_mix' });
        if (riskBuf) { const rb = auxBatch(riskBuf, CFG.k.riskAux); ac.auxStep(rb.X, rb.M, { mode: 'mse', coef: 1, tag: 'risk' }); }   // 위험 시범 복습
        if (selfBuf) { const sb = auxBatch(selfBuf, P.auxBatch); ac.auxStep(sb.X, sb.M, { mode: 'mse', coef: 1, tag: 'self' }); }   // N: 자기 증류 보존
      } else if (FD && fbuf.n >= 256) { const b = auxBatch(fbuf, P.auxBatch); auxF += ac.auxStep(b.X, b.M, { mode: 'mse', coef: CFG.fdagger.coef, tag: 'failure' }); }
      if (replay) { const b = auxBatch(replay, P.auxBatch); auxR += ac.auxStep(b.X, b.M, { mode: 'mse', coef: P.replay.coef, tag: 'replay' }); }
      if (dist) { const b = auxBatch(dist, P.auxBatch); auxD += ac.auxStep(b.X, b.M, { mode: 'kl', logStdT: teaLogStd, coef: P.distill.coef, tag: 'distill' }); }
    }
    ac.afterAux();
  }
  if (INSTR) {
    const pi2 = snapPi(), cum = METER.report();
    INSTR.logUpdate({ u, critOnly, rewPerStep: rs / N, fails, eps, ppo: { pg: st.pg, vf: st.vf, klAnchor: st.kl, approxKL: st.approxKL, gradNormActor: st.gradNormActor, gradNormCritic: st.gradNormCritic },
      aux: { failureMSE: auxF / P.auxStepsPerUpdate, replayMSE: auxR / P.auxStepsPerUpdate, distillKL: auxD / P.auxStepsPerUpdate },
      probeAction: { byPPO: probeActionDelta(pi0, pi1, PROBE), byAux: probeActionDelta(pi1, pi2, PROBE), vsStart: probeActionDelta(stuPi, pi2, PROBE) },
      paths: METER.takeWindow(), cumulative: { totalRelChange: cum.totalRelChange, share: Object.fromEntries(Object.entries(cum.paths).map(([k, v]) => [k, v.shareOfTotal])), netMoveRel: Object.fromEntries(Object.entries(cum.paths).map(([k, v]) => [k, v.netMoveRel])) },
      buffers: { failure: fbuf.n, normal: nbuf ? nbuf.n : null, self: selfBuf ? selfBuf.n : null, replay: replay ? replay.n : null } });
    if (u % INST_EVERY === INST_EVERY - 1) instEval(u);
  }
  curve.push({ u, rew: +(rs / N).toFixed(4), fails, eps, vf: +st.vf.toFixed(3), replay: +(auxR / P.auxStepsPerUpdate).toFixed(4), distill: +(auxD / P.auxStepsPerUpdate).toFixed(4) });
  if (u % 10 === 9) log(`PPO ${u + 1}/${U} · 보상/스텝 ${(rs / N).toFixed(3)} · 실패 ${fails}/${eps} · 재생 MSE ${(auxR / P.auxStepsPerUpdate).toFixed(4)} · 증류 KL ${(auxD / P.auxStepsPerUpdate).toFixed(4)}`);
}
const wDelta = (() => { const a = flat(ac.pi); let d = 0, n = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - w0[i]) ** 2; n += w0[i] ** 2; } return Math.sqrt(d / n); })();
fs.writeFileSync(path.join(OUT, 'model.json'), JSON.stringify({ ...ac.exportActor(), obsNorm: stuJ.obsNorm, obs: stuJ.obs, schema: stuJ.schema, champion: `P5 arm ${ARM} seed ${SEED}`, trainedAt: new Date().toISOString(), config: CFG }));
const ev = evalSuite(ac.pi, norm, [3, 5, 1, 2], 50);
for (const lv of [3, 5, 1, 2]) log(`${LEVEL_NAME[lv]}: ${fmtRow(ev[lv])}`);
if (FD) fs.writeFileSync(path.join(OUT, 'failure-buffer-meta.json'), JSON.stringify({ normalBuffer: nbuf ? nbuf.n : null, riskDemo: riskBuf ? riskBuf.n : null, n: fbuf.n, byCat: fbuf.byCat, duplicatesSkipped: fbuf.dup, capSkipped: fbuf.capDrop, sample: fbuf.meta.slice(0, 200) }, null, 1));
if (YLABEL) fs.writeFileSync(path.join(OUT, 'yellow-label.json'), JSON.stringify({ rule: YLABEL, labelsComputed: YL.n, labelsDifferentFromR0: YL.diff }, null, 1));
fs.writeFileSync(path.join(OUT, 'results.json'), JSON.stringify({ arm: ARM, seed: SEED, weightDelta: wDelta, curve, eval: ev, curriculum: curr ? curr.summary() : null, failureBuffer: FD ? { n: fbuf.n, byCat: fbuf.byCat, rounds: fRounds } : null, minutes: (Date.now() - T0) / 60000 }, null, 1));
log(`완료 · 출발점 대비 가중치 변화 ${wDelta.toFixed(4)}`);
if (INSTR) { const si = INSTR.seedIndependence(); const fin = METER.report(); fs.writeFileSync(path.join(INST_DIR, 'path-summary.json'), JSON.stringify(fin, null, 1)); INSTR.finish({ weightDelta: wDelta, finalEvalSeeds: '900000..900049 (results.json)', seedIndependence: si }); log(`계측 완료 · 시드 독립성 ${JSON.stringify(si)}`); }
