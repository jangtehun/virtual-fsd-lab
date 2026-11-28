// P12 황색 신호 규칙 검증 (기존 전문가 규칙·레이블 불변 · 후보 규칙은 이 파일 안의 평가 전용 함수 · 학습 없음)
//  기존 규칙(expert.js): 적색은 정지, 황색은 d > v²/(2·3.5)이면 정지 아니면 진행 — 남은 황색 시간을 쓰지 않음
//  후보 규칙(candidateDecision): 남은 황색 시간 yRem · 속도 v · 정지선 거리 d(앞범퍼) · 위반 판정 지점(차량 중심 = d + hl)
//   1) 편안 정지 가능(필요 감속 ≤ 3.5)            → stop
//   2) 현 속도로 황색 안 중심 통과                  → go
//   3) 단호한 정지 가능(필요 감속 ≤ 5.0)            → stop_firm
//   4) 최대 가속(3 m/s², 최고 속도 제한)으로 통과   → go_accel
//   5) 최대 제동(7)으로 정지 가능                    → stop_hard
//   6) 둘 다 불가(물리적 딜레마)                     → dilemma (최대 제동: 정지선 통과 속도 최소화)
//  범주(기존 규칙 판단 기준, 상태의 물리량으로 계산):
//   c1 안전 정지 가능(필요 감속 ≤ 5)한데 통과 · c2 최대 제동으로도 정지 불가(> 7)한데 정지 · c3 진행인데 최대 가속으로도 황색 안 통과 불가
//   c4 물리적 딜레마(정지 불가 ∧ 통과 불가) · c5 급제동(5 < 필요 감속 ≤ 7로 정지) 또는 급가속(통과에 2 m/s² 초과 필요) 유발
//  데이터: (a) 물리 격자 (b) L3·L5(황색 1.5초) P11 접근 상태 (c) 도시 시나리오(황색 3.0초; L2 평가 도로에는 신호가 없음) 실측 접근
//  반사실: 판단이 다른 접근마다 같은 상태(행동 열 재생)에서 '기존 규칙 전문가' vs '후보 규칙을 적용한 평가 전용 제어기' 주행
//  node scripts/p12/yellow-rule.mjs → experiments/oss/P12/yellow-rule.json
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal, expertAction } from '../../src/agents/expert.js';
import { generateScenario } from '../../src/scenarios/generator.js';
import { CONFIG } from '../../src/config.js';

const OUT = 'experiments/oss/P12/yellow-rule.json', COMF = 3.5, SAFE = 5.0, MAXB = CONFIG.vehicle.maxBrake, MAXA = CONFIG.vehicle.maxAccel, VMAX = CONFIG.vehicle.maxSpeed, IDM_AMAX = 2.0, RANGE = 70;
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x ?? null : Math.round(x * 1000) / 1000);
const tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});

export function physics({ v, d, yRem, hl }) {
  const dc = d + hl, req = (v * v) / (2 * Math.max(0.05, d));
  const tConst = v > 0.05 ? dc / v : Infinity;
  // 최대 가속(최고 속도 제한) 통과 시간
  const tUp = Math.max(0, (VMAX - v) / MAXA), dUp = v * tUp + 0.5 * MAXA * tUp * tUp;
  const tMaxA = dc <= dUp ? (-v + Math.sqrt(v * v + 2 * MAXA * dc)) / MAXA : tUp + (dc - dUp) / VMAX;
  const needA = yRem > 0 ? (2 * (dc - v * yRem)) / (yRem * yRem) : Infinity;
  return { dc, req, tConst, tMaxA, needA, canStopComfort: req <= COMF, canStopSafe: req <= SAFE, canStopMax: req <= MAXB, canPassConst: tConst <= yRem, canPassMaxA: tMaxA <= yRem };
}
export const expertRuleDecision = ({ v, d }) => (d > (v * v) / (2 * COMF) ? 'stop' : 'go');
export function candidateDecision(st) {
  const p = physics(st);
  if (p.canStopComfort) return 'stop';
  if (p.canPassConst) return 'go';
  if (p.canStopSafe) return 'stop_firm';
  if (p.canPassMaxA) return 'go_accel';
  if (p.canStopMax) return 'stop_hard';
  return 'dilemma';
}
const isGo = (dec) => dec === 'go' || dec === 'go_accel';
export function categories(st, dec) {
  const p = physics(st), c = [];
  if (isGo(dec) && p.canStopSafe) c.push('c1_safeStopButGo');
  if (!isGo(dec) && !p.canStopMax) c.push('c2_cannotStopButStop');
  if (isGo(dec) && !p.canPassMaxA) c.push('c3_goButCannotPassMaxA');
  if (!p.canStopMax && !p.canPassMaxA) c.push('c4_dilemma');
  if ((!isGo(dec) && p.req > SAFE && p.canStopMax) || (isGo(dec) && !p.canPassConst && p.needA > IDM_AMAX)) c.push('c5_harsh');
  return c;
}

// ---- (a) 물리 격자
function grid(yRem, hl) {
  const cells = []; for (let v = 1; v <= 14.001; v += 0.25) for (let d = 0; d <= 60.001; d += 0.25) { const st = { v, d, yRem, hl }, e = expertRuleDecision(st), k = candidateDecision(st); cells.push({ e, k, cat: categories(st, e), catK: categories(st, k) }); }
  const dis = cells.filter((c) => isGo(c.e) !== isGo(c.k));
  return { cells: cells.length, disagree: dis.length, disagreeByDir: tab(dis, (c) => `${c.e}→${c.k}`), expertCats: tab(cells.flatMap((c) => c.cat), (x) => x), candidateCats: tab(cells.flatMap((c) => c.catK), (x) => x), disagreeExpertCats: tab(dis.flatMap((c) => c.cat), (x) => x) };
}
// ---- 평가 전용 제어기: 전문가 행동 + 이 교차로 황색 판단만 규칙에 따라 고정(접근 시작 시 결정, 통과/정지까지 유지)
function ruleController(rule, inter) {
  let dec = null;
  return (env) => {
    const ea = env.expertAct(), ns = env.nav ? nextSignal(env.world, env.ego) : null;
    if (!ns || ns.inter.id !== inter || ns.stopDist <= -0.5) return ea;
    const v = env.ego.v, d = ns.stopDist, L = env.world.lights.L, loc = env.world.lights._local(ns.inter.id, env.ego.route.path), yRem = L.green + L.yellow - loc;
    if (dec === null && ns.state !== 'green') dec = rule === 'expert' ? expertRuleDecision({ v, d }) : candidateDecision({ v, d, yRem: Math.max(0, yRem), hl: env.ego.hl });
    if (dec === null || rule === 'expert') return ea;
    const why = expertAction(env.world, env.ego).reason;
    if (isGo(dec)) { if (why !== 'red light') return ea; const p = physics({ v, d, yRem: Math.max(0.05, yRem), hl: env.ego.hl }), aNeed = Math.min(MAXA, Math.max(0, p.needA)); return [ea[0], Math.max(0, aNeed / 7, Math.min(MAXA / 7, 0.15))]; }
    const D = Math.min(MAXB, (v * v) / (2 * Math.max(0.3, d - 0.5)) * 1.05); return [ea[0], Math.min(ea[1], -D / 7)];
  };
}
function trackFrom(env, o, inter, act, maxSteps = 15 * 15) {
  let prevCur = null, maxDecel = 0, maxAcc = 0, prevV = env.ego.v;
  for (let s = 0; s < maxSteps; s++) {
    const ns = env.nav ? nextSignal(env.world, env.ego) : null; if (ns && ns.inter.id === inter) prevCur = ns.stopDist + env.ego.hl;
    const a = act(env, o), r = env.step(a); o = r.obs; const dv = (env.ego.v - prevV) * 15; prevV = env.ego.v; maxDecel = Math.max(maxDecel, -dv); maxAcc = Math.max(maxAcc, dv);
    const n2 = env.nav ? nextSignal(env.world, env.ego) : null;
    if (n2 && n2.inter.id === inter && prevCur !== null && prevCur > 0 && n2.stopDist + env.ego.hl <= 0) return { outcome: n2.state === 'red' ? 'crossRed' : `cross_${n2.state}`, maxDecel: r3(maxDecel), maxAcc: r3(maxAcc), vCross: r3(env.ego.v) };
    if (r.done || r.truncated) return { outcome: `end_${r.info.reason || 'trunc'}`, maxDecel: r3(maxDecel), maxAcc: r3(maxAcc) };
    if (env.ego.v < 0.3 && n2 && n2.inter.id === inter && n2.stopDist + env.ego.hl > 0) return { outcome: 'stopped', stopGap: r3(n2.stopDist), maxDecel: r3(maxDecel), maxAcc: r3(maxAcc) };
    if (!n2 || n2.inter.id !== inter) return { outcome: prevCur !== null && prevCur <= 0.5 ? 'passed' : 'lost', maxDecel: r3(maxDecel), maxAcc: r3(maxAcc) };
  }
  return { outcome: 'timeout', maxDecel: r3(maxDecel), maxAcc: r3(maxAcc) };
}
const MODELS = [['expert', null], ['cand', 'public/models/ppo-l3-candidate.json'], ...[4, 5, 6, 7, 8, 9].map((s) => [`M${s}`, `experiments/oss/P9-verify/M-seed${s}/model.json`]), ...[4, 5, 6, 7, 8, 9].map((s) => [`N${s}`, `experiments/oss/P9-final/N-seed${s}/model.json`])];
const pol = (name) => { const f = MODELS.find(([n]) => n === name)[1]; if (!f) return (env) => env.expertAct(); const m = JSON.parse(fs.readFileSync(f, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N); return (env, o) => { const a = pi.forward(norm.apply(o, nb)); return [a[0], a[1]]; }; };
// 같은 상태 재현 후 두 규칙 제어기로 주행
function compareAt(make, policy, stepIdx, inter) {
  const out = {};
  for (const rule of ['expert', 'candidate']) {
    const env = new DrivingEnv(); let o = make(env); for (let i = 0; i < stepIdx; i++) { const r = env.step(policy(env, o)); o = r.obs; }
    out[rule] = trackFrom(env, o, inter, ruleController(rule, inter));
  }
  return out;
}
// 접근 수집 (주행하며 황색 첫 결정 상태 기록)
function collect(make, policy, meta) {
  const env = new DrivingEnv(); let o = make(env), r, k = 0; const seen = new Set(), list = [];
  do {
    const ns = env.nav ? nextSignal(env.world, env.ego) : null;
    if (ns && ns.state === 'yellow' && ns.stopDist > -0.5 && ns.stopDist < RANGE && !seen.has(ns.inter.id)) {
      seen.add(ns.inter.id); const L = env.world.lights.L, loc = env.world.lights._local(ns.inter.id, env.ego.route.path);
      list.push({ ...meta, step: k, inter: ns.inter.id, v: env.ego.v, d: ns.stopDist, yRem: L.green + L.yellow - loc, yellowLen: L.yellow, hl: env.ego.hl });
    }
    r = env.step(policy(env, o)); o = r.obs; k++;
  } while (!r.done && !r.truncated);
  return list;
}
const res = { def: { COMF, SAFE, MAXB, MAXA, VMAX, IDM_AMAX, note: '후보 규칙은 평가 전용. 기존 전문가 함수·레이블은 수정하지 않음' }, grid: {}, sets: {} };
const hl = new DrivingEnv().ego?.hl ?? CONFIG.vehicle.length / 2;
for (const y of [1.5, 3.0]) res.grid[y] = grid(y, hl);
console.log('grid', JSON.stringify(res.grid));
const SCEN = ['green_intersection', 'red_stop', 'left_turn', 'right_turn', 'crosswalk'];
const SETS = [
  { id: 'L3L5_yellow1.5', make: (lv, s) => (env) => env.reset(900000 + s, lv), items: [3, 5], n: 50 },
  { id: 'city_scenarios_yellow3.0', make: (t, s) => (env) => env.resetScenario(generateScenario(t, 900000 + s, 0.5)), items: SCEN, n: 50 },
];
for (const S of SETS) {
  const all = [];
  for (const [name] of MODELS) { const p = pol(name); for (const it of S.items) for (let s = 0; s < S.n; s++) all.push(...collect(S.make(it, s), p, { model: name, item: it, seed: 900000 + s })); }
  for (const a of all) { a.expertRule = expertRuleDecision(a); a.candRule = candidateDecision(a); a.phys = Object.fromEntries(Object.entries(physics(a)).map(([k, v]) => [k, typeof v === 'number' ? r3(v) : v])); a.catExpert = categories(a, a.expertRule); a.catCand = categories(a, a.candRule); a.disagree = isGo(a.expertRule) !== isGo(a.candRule); for (const k of ['v', 'd', 'yRem', 'hl']) a[k] = r3(a[k]); }
  const dis = all.filter((a) => a.disagree);
  // 반사실: 판단이 다른 접근 전부 + 같은 판단 접근 중 표본(모델별 최대 6) — 같은 상태에서 기존 규칙 전문가 vs 후보 규칙 제어기
  const agreeSample = []; const cnt = {}; for (const a of all.filter((a) => !a.disagree)) { if ((cnt[a.model] = (cnt[a.model] || 0) + 1) <= 6) agreeSample.push(a); }
  for (const a of [...dis, ...agreeSample]) { a.cf = compareAt(S.make(a.item, a.seed - 900000), pol(a.model), a.step, a.inter); }
  const cfTab = (X, rule) => tab(X, (a) => a.cf[rule].outcome);
  res.sets[S.id] = { approaches: all.length, byModel: tab(all, (a) => (a.model === 'expert' || a.model === 'cand' ? a.model : a.model[0])), yellowLen: tab(all, (a) => a.yellowLen),
    expertRule: tab(all, (a) => a.expertRule), candRule: tab(all, (a) => a.candRule), disagree: dis.length, disagreeByDir: tab(dis, (a) => `${a.expertRule}→${a.candRule}`),
    expertRuleCats: tab(all.flatMap((a) => a.catExpert), (x) => x), candRuleCats: tab(all.flatMap((a) => a.catCand), (x) => x), disagreeExpertCats: tab(dis.flatMap((a) => a.catExpert), (x) => x), disagreeNoCat: dis.filter((a) => !a.catExpert.length).length,
    cfDisagree: { n: dis.length, expert: cfTab(dis, 'expert'), candidate: cfTab(dis, 'candidate'), candMaxDecelMedian: r3(dis.map((a) => a.cf.candidate.maxDecel).sort((x, y) => x - y)[Math.floor(dis.length / 2)] ?? null) },
    cfAgreeSample: { n: agreeSample.length, expert: cfTab(agreeSample, 'expert'), candidate: cfTab(agreeSample, 'candidate') },
    cases: dis.slice(0, 400) };
  console.log(S.id, JSON.stringify({ ...res.sets[S.id], cases: undefined }));
}
fs.mkdirSync('experiments/oss/P12', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
