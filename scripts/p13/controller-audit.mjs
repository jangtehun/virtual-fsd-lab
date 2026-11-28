// P13 Phase 0 — 황색 제동 컨트롤러 동등성 감사 + 2×2 요인 실험 (학습 없음 · 저장 모델 결정론 재생 · 평가 전용 제어기)
//  판단(규칙)과 제어(컨트롤러)를 분리한다.
//   규칙  R0 기존: 황색 d > v²/(2·3.5) 이면 정지, 아니면 진행 (expert.js 그대로) · R1 후보: P12 candidateDecision (남은 황색·중심 통과 시간·필요 감속)
//         두 규칙 모두 매 결정 다시 평가(전문가와 같은 방식), 적색은 항상 정지(null → 기존 경로)
//   컨트롤러 K0 기존: expertAction(world, car, { lightDecision: 규칙 }) — 기존 IDM이 정지선 좌표(gap = stopDist, s0 = 1.5m)에 그대로 적용, '진행'이면 신호 장애물 없음
//            K1 후보(P12 수식): 정지 → min(신호 없는 기본 행동, −D/7), D = min(7, 1.05·v²/(2·max(0.3, d−0.5)));
//                              진행 → 기본 행동이 신호 외 물체로 감속 중이면 그대로, 아니면 max(0, 필요 가속/7, 0.15)
//   조건 A = R0+K0 (= 기존 전문가와 비트 동일해야 함) · B = R1+K0 · C = R0+K1 · D = R1+K1 · P12x = P12 원래 제어기(접근 시작 시 판단 고정)
//  같은 상태는 수집 주행의 행동 열을 그대로 재생해 만든다(위치·속도 일치 확인).
//  node scripts/p13/controller-audit.mjs <L35|city> → experiments/oss/P13/phase0/controller-audit-<set>.json
import fs from 'node:fs';
import { DrivingEnv, pedalsToAccelNorm } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal, expertAction } from '../../src/agents/expert.js';
import { generateScenario } from '../../src/scenarios/generator.js';
import { CONFIG } from '../../src/config.js';

const SET = process.argv[2] || 'L35', OUTDIR = 'experiments/oss/P13/phase0', HZ = 15, TRACK = 25 * HZ, RANGE = 70;
const COMF = 3.5, SAFE = 5.0, MAXB = CONFIG.vehicle.maxBrake, MAXA = CONFIG.vehicle.maxAccel, VMAX = CONFIG.vehicle.maxSpeed;
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x ?? null : Math.round(x * 1000) / 1000);
const tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});
const q = (a, p) => { a = a.filter((x) => x !== null && x !== undefined && Number.isFinite(x)).sort((x, y) => x - y); return a.length ? r3(a[Math.floor(p * (a.length - 1))]) : null; };

// ---- 물리량·규칙 (P12 yellow-rule.mjs와 같은 정의)
function physics({ v, d, yRem, hl }) {
  const dc = d + hl, req = (v * v) / (2 * Math.max(0.05, d)), tConst = v > 0.05 ? dc / v : Infinity;
  const tUp = Math.max(0, (VMAX - v) / MAXA), dUp = v * tUp + 0.5 * MAXA * tUp * tUp;
  const tMaxA = dc <= dUp ? (-v + Math.sqrt(v * v + 2 * MAXA * dc)) / MAXA : tUp + (dc - dUp) / VMAX;
  const needA = yRem > 0 ? (2 * (dc - v * yRem)) / (yRem * yRem) : Infinity;
  return { dc, req, tConst, tMaxA, needA, canStopComfort: req <= COMF, canStopSafe: req <= SAFE, canStopMax: req <= MAXB, canPassConst: tConst <= yRem, canPassMaxA: tMaxA <= yRem };
}
function candidateDecision(st) { const p = physics(st); if (p.canStopComfort) return 'stop'; if (p.canPassConst) return 'go'; if (p.canStopSafe) return 'stop_firm'; if (p.canPassMaxA) return 'go_accel'; if (p.canStopMax) return 'stop_hard'; return 'dilemma'; }
const isGo = (d) => d === 'go' || d === 'go_accel';
const yRemOf = (world, sig, car) => { const L = world.lights.L, loc = world.lights._local(sig.inter.id, car.route.path); return L.green + L.yellow - loc; };
const RULES = {
  R0: () => () => null,   // 기존 규칙 = 기본 경로
  R1: (world) => (sig, car) => (sig.state === 'yellow' ? (isGo(candidateDecision({ v: car.v, d: sig.stopDist, yRem: Math.max(0, yRemOf(world, sig, car)), hl: car.hl })) ? 'go' : 'stop') : null),
};
const ruleDecisionNow = (rule, world, sig, car) => { if (sig.state === 'red') return 'stop'; if (sig.state !== 'yellow') return null; if (rule === 'R0') return sig.stopDist > (car.v * car.v) / (2 * COMF) ? 'stop' : 'go'; return RULES.R1(world)(sig, car); };
const toAct = (ex, v) => [ex.steer, pedalsToAccelNorm(ex.throttle, ex.brake, v)];
// 컨트롤러: (env, rule) → { act, info }
function K0(env, rule) { const ex = expertAction(env.world, env.ego, { lightDecision: RULES[rule](env.world) }); return { act: toAct(ex, env.ego.v), info: { reason: ex.reason } }; }
function K1(env, rule) {
  const w = env.world, e = env.ego, base = expertAction(w, e, { lightDecision: () => 'go' }), ba = toAct(base, e.v), ns = env.nav ? nextSignal(w, e) : null;
  if (!ns || ns.stopDist <= -0.5 || ns.stopDist >= RANGE || ns.state === 'green') return { act: ba, info: { reason: base.reason, mode: 'base' } };
  const dec = ruleDecisionNow(rule, w, ns, e), v = e.v, d = ns.stopDist;
  if (dec === 'stop') { const den = Math.max(0.3, d - 0.5), D = Math.min(MAXB, ((v * v) / (2 * den)) * 1.05); return { act: [ba[0], Math.min(ba[1], -D / 7)], info: { mode: 'stop', D, floorActive: d - 0.5 < 0.3, d, v } }; }
  if (base.reason !== 'cruise' && base.reason !== 'curve' && base.reason !== 'turn' && ba[1] < 0) return { act: ba, info: { mode: 'go_keepBase', reason: base.reason } };
  const p = physics({ v, d, yRem: Math.max(0.05, yRemOf(w, ns, e)), hl: e.hl }), aNeed = Math.min(MAXA, Math.max(0, p.needA));
  return { act: [ba[0], Math.max(0, aNeed / 7, Math.min(MAXA / 7, 0.15))], info: { mode: 'go' } };
}
// K1L 후보(계층형, 공정 비교용): 같은 판단을 받은 기존 컨트롤러(K0) 출력 위에 P12 감속 수식을 겹친다 → IDM의 정지선 장애물이 정지를 붙잡아 준다.
//   정지 → min(K0, −D/7) · 진행 → K0가 신호 외 물체로 감속 중이면 K0, 아니면 max(K0, 필요 가속/7, 0.15) · 판단은 매 결정 재평가(고정 없음 → 녹색이면 해제)
function K1L(env, rule) {
  const w = env.world, e = env.ego, k0 = expertAction(w, e, { lightDecision: RULES[rule](w) }), ka = toAct(k0, e.v), ns = env.nav ? nextSignal(w, e) : null;
  if (!ns || ns.stopDist <= -0.5 || ns.stopDist >= RANGE || ns.state === 'green') return { act: ka, info: { reason: k0.reason, mode: 'K0' } };
  const dec = ruleDecisionNow(rule, w, ns, e), v = e.v, d = ns.stopDist;
  if (dec === 'stop') { const den = Math.max(0.3, d - 0.5), D = Math.min(MAXB, ((v * v) / (2 * den)) * 1.05); return { act: [ka[0], Math.min(ka[1], -D / 7)], info: { mode: 'stop', D, floorActive: d - 0.5 < 0.3, d, v } }; }
  if (!['cruise', 'curve', 'turn', 'red light'].includes(k0.reason) && ka[1] < 0) return { act: ka, info: { mode: 'go_keepK0', reason: k0.reason } };
  const p = physics({ v, d, yRem: Math.max(0.05, yRemOf(w, ns, e)), hl: e.hl }), aNeed = Math.min(MAXA, Math.max(0, p.needA));
  return { act: [ka[0], Math.max(ka[1], aNeed / 7, Math.min(MAXA / 7, 0.15))], info: { mode: 'go' } };
}
// P12 원래 제어기(재현용): 판단을 접근 시작에서 고정, 전문가 행동(기존 규칙 포함)에 덮어씀
function P12x(inter) {
  let dec = null;
  return (env) => {
    const ea = env.expertAct(), ns = env.nav ? nextSignal(env.world, env.ego) : null;
    if (!ns || ns.inter.id !== inter || ns.stopDist <= -0.5) return { act: ea, info: { mode: 'expert' } };
    const v = env.ego.v, d = ns.stopDist, yRem = yRemOf(env.world, ns, env.ego);
    if (dec === null && ns.state !== 'green') dec = candidateDecision({ v, d, yRem: Math.max(0, yRem), hl: env.ego.hl });
    if (dec === null) return { act: ea, info: { mode: 'expert' } };
    const why = expertAction(env.world, env.ego).reason;
    if (isGo(dec)) { if (why !== 'red light') return { act: ea, info: { mode: 'go_expert' } }; const p = physics({ v, d, yRem: Math.max(0.05, yRem), hl: env.ego.hl }), aNeed = Math.min(MAXA, Math.max(0, p.needA)); return { act: [ea[0], Math.max(0, aNeed / 7, Math.min(MAXA / 7, 0.15))], info: { mode: 'go' } }; }
    const den = Math.max(0.3, d - 0.5), D = Math.min(MAXB, ((v * v) / (2 * den)) * 1.05); return { act: [ea[0], Math.min(ea[1], -D / 7)], info: { mode: 'stop', D, floorActive: d - 0.5 < 0.3, d, v, latched: true } };
  };
}
const ALLC = { A: (env) => K0(env, 'R0'), B: (env) => K0(env, 'R1'), C: (env) => K1(env, 'R0'), D: (env) => K1(env, 'R1'), C2: (env) => K1L(env, 'R0'), D2: (env) => K1L(env, 'R1') };
const CSEL = (process.argv[3] || 'A,B,C,D').split(','), FULL = !process.argv[3];
const CONDS = Object.fromEntries(CSEL.map((c) => [c, ALLC[c]]));

// 추적: 정지선 통과까지(+ 통과 시 신호), 정지 시 녹색 후 재출발·통과까지, 최대 25초. 감속 궤적 기록
function track(env, o, inter, ctl, extra = null) {
  const out = { traj: [], events: {} }; let prevCur = null, prevV = env.ego.v, dist = 0, px = env.ego.x, pz = env.ego.z, stoppedAt = null, greenAt = null, maxDec = { a: 0 }, sumDec = 0;
  const v0 = env.ego.v, ns0 = nextSignal(env.world, env.ego), d0 = ns0 && ns0.inter.id === inter ? ns0.stopDist : null;
  for (let s = 0; s < TRACK; s++) {
    const ns = env.nav ? nextSignal(env.world, env.ego) : null, same = ns && ns.inter.id === inter;
    if (same) prevCur = ns.stopDist + env.ego.hl;
    const { act, info } = ctl(env, s);
    const r = env.step(act); o = r.obs;
    dist += Math.hypot(env.ego.x - px, env.ego.z - pz); px = env.ego.x; pz = env.ego.z;
    const dec = (prevV - env.ego.v) * HZ; prevV = env.ego.v;
    const n2 = env.nav ? nextSignal(env.world, env.ego) : null, same2 = n2 && n2.inter.id === inter;
    if (stoppedAt === null && dec > maxDec.a) maxDec = { a: dec, s, v: env.ego.v, d: same2 ? n2.stopDist : null, cmd: act[1], info };
    if (stoppedAt === null && dec > 0) sumDec += dec;
    if (s % 3 === 0 && out.traj.length < 130) out.traj.push([r3((s + 1) / HZ), r3(env.ego.v), same2 ? r3(n2.stopDist) : null, same2 ? n2.state[0] : null, r3(act[1]), info && info.D !== undefined ? r3(info.D) : null]);
    if (same2 && stoppedAt === null && env.ego.v < 0.3 && n2.stopDist + env.ego.hl > 0) stoppedAt = { s, t: (s + 1) / HZ, gap: n2.stopDist, dist, state: n2.state };
    if (stoppedAt && greenAt === null && same2 && n2.state === 'green') greenAt = (s + 1) / HZ;
    if (same2 && prevCur !== null && prevCur > 0 && n2.stopDist + env.ego.hl <= 0) { out.events.cross = { t: (s + 1) / HZ, state: n2.state, v: env.ego.v, dist }; break; }
    if (r.done || r.truncated) { out.events.end = r.info.reason || 'truncated'; break; }
    if (!same2 && prevCur !== null && prevCur <= 0.5) { out.events.cross = { t: (s + 1) / HZ, state: 'unseen', v: env.ego.v, dist }; break; }
  }
  const c = out.events.cross, st = stoppedAt;
  let outcome;
  if (c && c.state === 'red' && !st) outcome = 'crossRed';
  else if (c && c.state === 'red' && st) outcome = 'stopThenCrossRed';
  else if (c && !st) outcome = c.state === 'yellow' ? 'crossYellow' : `cross_${c.state}`;
  else if (c && st) outcome = 'stopThenGo';
  else if (out.events.end) outcome = st ? `stopThenEnd_${out.events.end}` : `end_${out.events.end}`;
  else outcome = st ? (greenAt !== null ? 'stopped_noRestartAfterGreen' : 'stopped_waiting') : 'crawl_noStop_noCross';
  return { outcome, v0: r3(v0), d0: r3(d0), stop: st ? { t: r3(st.t), gap: r3(st.gap), dist: r3(st.dist), meanDecel: r3(v0 / Math.max(1e-3, st.t)) } : null, greenAt: r3(greenAt), restartDelay: st && c && greenAt !== null ? r3(c.t - greenAt) : null,
    cross: c ? { t: r3(c.t), state: c.state, v: r3(c.v) } : null, end: out.events.end || null, maxDecel: { a: r3(maxDec.a), atV: r3(maxDec.v), atD: r3(maxDec.d), cmd: r3(maxDec.cmd), mode: maxDec.info ? maxDec.info.mode ?? maxDec.info.reason : null, D: maxDec.info ? r3(maxDec.info.D) : null, floorActive: maxDec.info ? maxDec.info.floorActive ?? null : null }, traj: out.traj };
}
// P12 추적기(15초, 정지 즉시 종료)와 같은 판정 — P12 수치 재현용
function trackP12(env, o, inter, ctl) {
  let prevCur = null, maxDecel = 0, prevV = env.ego.v;
  for (let s = 0; s < 15 * 15; s++) {
    const ns = env.nav ? nextSignal(env.world, env.ego) : null; if (ns && ns.inter.id === inter) prevCur = ns.stopDist + env.ego.hl;
    const r = env.step(ctl(env).act); o = r.obs; const dv = (env.ego.v - prevV) * 15; prevV = env.ego.v; maxDecel = Math.max(maxDecel, -dv);
    const n2 = env.nav ? nextSignal(env.world, env.ego) : null;
    if (n2 && n2.inter.id === inter && prevCur !== null && prevCur > 0 && n2.stopDist + env.ego.hl <= 0) return { outcome: n2.state === 'red' ? 'crossRed' : `cross_${n2.state}`, maxDecel: r3(maxDecel) };
    if (r.done || r.truncated) return { outcome: `end_${r.info.reason || 'trunc'}`, maxDecel: r3(maxDecel) };
    if (env.ego.v < 0.3 && n2 && n2.inter.id === inter && n2.stopDist + env.ego.hl > 0) return { outcome: 'stopped', maxDecel: r3(maxDecel) };
    if (!n2 || n2.inter.id !== inter) return { outcome: prevCur !== null && prevCur <= 0.5 ? 'passed' : 'lost', maxDecel: r3(maxDecel) };
  }
  return { outcome: 'timeout', maxDecel: r3(maxDecel) };
}

const MODELS = [['expert', null], ['cand', 'public/models/ppo-l3-candidate.json'], ...[4, 5, 6, 7, 8, 9].map((s) => [`M${s}`, `experiments/oss/P9-verify/M-seed${s}/model.json`]), ...[4, 5, 6, 7, 8, 9].map((s) => [`N${s}`, `experiments/oss/P9-final/N-seed${s}/model.json`])];
const pol = (f) => { if (!f) return (env) => env.expertAct(); const m = JSON.parse(fs.readFileSync(f, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N); return (env, o) => { const a = pi.forward(norm.apply(o, nb)); return [a[0], a[1]]; }; };
const SCEN = ['green_intersection', 'red_stop', 'left_turn', 'right_turn', 'crosswalk'];
const S = SET === 'city' ? { items: SCEN, make: (t, s) => (env) => env.resetScenario(generateScenario(t, 900000 + s, 0.5)) } : { items: [3, 5], make: (lv, s) => (env) => env.reset(900000 + s, lv) };

const approaches = [];
let aEqualsExpert = true, replayMismatch = 0;
for (const [name, f] of MODELS) {
  const p = pol(f);
  for (const it of S.items) for (let s = 0; s < 50; s++) {
    const make = S.make(it, s), env = new DrivingEnv(); let o = make(env), r, k = 0; const acts = [], seen = new Set(), found = [];
    do {
      const ns = env.nav ? nextSignal(env.world, env.ego) : null;
      if (ns && ns.state === 'yellow' && ns.stopDist > -0.5 && ns.stopDist < RANGE && !seen.has(ns.inter.id)) { seen.add(ns.inter.id); found.push({ step: k, inter: ns.inter.id, v: env.ego.v, d: ns.stopDist, yRem: yRemOf(env.world, ns, env.ego), yellowLen: env.world.lights.L.yellow, hl: env.ego.hl, x: env.ego.x, z: env.ego.z }); }
      const a = p(env, o); acts.push(a); r = env.step(a); o = r.obs; k++;
    } while (!r.done && !r.truncated);
    for (const A of found) {
      const ap = { model: name, item: it, seed: 900000 + s, inter: A.inter, step: A.step, v: r3(A.v), d: r3(A.d), yRem: r3(A.yRem), yellowLen: A.yellowLen, ruleR0: A.d > (A.v * A.v) / (2 * COMF) ? 'stop' : 'go', ruleR1: candidateDecision(A), phys: Object.fromEntries(Object.entries(physics(A)).map(([kk, vv]) => [kk, typeof vv === 'number' ? r3(vv) : vv])), res: {} };
      ap.disagree = isGo(ap.ruleR0) !== isGo(ap.ruleR1);
      const replay = () => { const e2 = new DrivingEnv(); let o2 = make(e2); for (let i = 0; i < A.step; i++) o2 = e2.step(acts[i]).obs; if (e2.ego.x !== A.x || e2.ego.z !== A.z) replayMismatch++; return { e2, o2 }; };
      for (const [c, ctl] of Object.entries(CONDS)) { const { e2, o2 } = replay(); ap.res[c] = track(e2, o2, A.inter, (env) => ctl(env)); }
      if (FULL) { const { e2, o2 } = replay(); const c12 = P12x(A.inter); ap.res.P12x = track(e2, o2, A.inter, (env) => c12(env)); }
      if (FULL) { const { e2, o2 } = replay(); const c12 = P12x(A.inter); ap.p12tracker = { P12x: trackP12(e2, o2, A.inter, (env) => c12(env)) }; const r2 = replay(); ap.p12tracker.expert = trackP12(r2.e2, r2.o2, A.inter, (env) => ({ act: env.expertAct() })); }
      // A(R0+K0) = 기존 전문가와 같은지: 같은 상태에서 env.expertAct()로 추적한 결과와 비교
      if (CONDS.A) { const { e2, o2 } = replay(); const ex = track(e2, o2, A.inter, (env) => ({ act: env.expertAct(), info: {} })); if (JSON.stringify({ ...ex, maxDecel: { ...ex.maxDecel, mode: null } , traj: ex.traj.map((t) => t.slice(0, 5)) }) !== JSON.stringify({ ...ap.res.A, maxDecel: { ...ap.res.A.maxDecel, mode: null }, traj: ap.res.A.traj.map((t) => t.slice(0, 5)) })) aEqualsExpert = false; }
      approaches.push(ap);
    }
  }
  console.log(SET, name, approaches.length);
}
// ---- 집계
const CN = FULL ? ['A', 'B', 'C', 'D', 'P12x'] : CSEL;
const isRed = (o) => o === 'crossRed' || o === 'stopThenCrossRed';
const isTimeoutish = (o) => o.startsWith('stopped_') || o === 'crawl_noStop_noCross' || o.startsWith('stopThenEnd_truncated') || o === 'end_truncated';
const summ = (X) => Object.fromEntries(CN.map((c) => { const R = X.map((a) => a.res[c]); return [c, { n: R.length, outcomes: tab(R, (r) => r.outcome), red: R.filter((r) => isRed(r.outcome)).length, stopped: R.filter((r) => r.stop).length, timeoutish: R.filter((r) => isTimeoutish(r.outcome)).length,
  maxDecel: { p50: q(R.map((r) => r.maxDecel.a), 0.5), p90: q(R.map((r) => r.maxDecel.a), 0.9) }, maxDecelWhenStopping: { p50: q(R.filter((r) => r.stop).map((r) => r.maxDecel.a), 0.5) }, stopGap: { p50: q(R.filter((r) => r.stop).map((r) => r.stop.gap), 0.5), p10: q(R.filter((r) => r.stop).map((r) => r.stop.gap), 0.1) }, stopTime: q(R.filter((r) => r.stop).map((r) => r.stop.t), 0.5), meanDecel: q(R.filter((r) => r.stop).map((r) => r.stop.meanDecel), 0.5), restartDelay: q(R.map((r) => r.restartDelay), 0.5), floorAtMaxDecel: R.filter((r) => r.maxDecel.floorActive).length }]; }));
// 2×2 효과 (적색 통과 비율, 도로 군집 부트스트랩)
function effects(X, metric) {
  const [cA, cB, cC, cD] = FULL ? ['A', 'B', 'C', 'D'] : CSEL;
  const val = (a, c) => (metric(a.res[c]) ? 1 : 0), est = (Y) => { const m = (c) => Y.reduce((s, a) => s + val(a, c), 0) / Y.length; const A = m(cA), B = m(cB), C = m(cC), D = m(cD); return { A, B, C, D, rule: ((B - A) + (D - C)) / 2, controller: ((C - A) + (D - B)) / 2, interaction: (D - C) - (B - A) }; };
  const pt = est(X), roads = {}; for (const a of X) (roads[`${a.item}|${a.seed}`] ||= []).push(a); const keys = Object.keys(roads);
  let t = 7; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; }; const bs = { rule: [], controller: [], interaction: [] };
  for (let b = 0; b < 2000; b++) { const Y = []; for (let i = 0; i < keys.length; i++) Y.push(...roads[keys[Math.floor(R() * keys.length)]]); const e = est(Y); for (const k of Object.keys(bs)) bs[k].push(e[k]); }
  const ci = (xs) => [q(xs, 0.025), q(xs, 0.975)];
  return { ...Object.fromEntries(Object.entries(pt).map(([k, v]) => [k, r3(v)])), ci: { rule: ci(bs.rule), controller: ci(bs.controller), interaction: ci(bs.interaction) }, roads: keys.length };
}
const dis = approaches.filter((a) => a.disagree), agree = approaches.filter((a) => !a.disagree);
const res = { set: SET, n: approaches.length, yellowLen: tab(approaches, (a) => a.yellowLen), byModel: tab(approaches, (a) => (a.model === 'expert' || a.model === 'cand' ? a.model : a.model[0])), disagree: dis.length, disagreeByDir: tab(dis, (a) => `${a.ruleR0}→${a.ruleR1}`), aEqualsExpert, replayMismatch,
  conds: CN, p12tie: !FULL ? null : { disagreeP12x: tab(dis, (a) => a.p12tracker.P12x.outcome), disagreeExpert: tab(dis, (a) => a.p12tracker.expert.outcome), disagreeP12xMaxDecelP50: q(dis.map((a) => a.p12tracker.P12x.maxDecel), 0.5) },
  all: summ(approaches), disagreeSet: summ(dis), agreeSet: summ(agree),
  effectsRed: { all: effects(approaches, (r) => isRed(r.outcome)), disagree: dis.length ? effects(dis, (r) => isRed(r.outcome)) : null },
  effectsTimeout: { all: effects(approaches, (r) => isTimeoutish(r.outcome)) }, effectsHardBrake: { all: effects(approaches, (r) => r.maxDecel.a > 6) },
  approaches };
fs.mkdirSync(OUTDIR, { recursive: true }); fs.writeFileSync(`${OUTDIR}/controller-audit-${SET}${FULL ? '' : '-' + CSEL.join('')}.json`, JSON.stringify(res));
console.log(JSON.stringify({ ...res, approaches: undefined }, null, 1));
