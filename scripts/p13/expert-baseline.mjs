// P13 Phase 0 게이트: 규칙·컨트롤러 조합별 '전문가 기준선' (평가 전용 운전자, 학습 없음)
//  A = 기존 전문가(env.expertAct) · B = 후보 규칙 + 기존 컨트롤러(expertAction lightDecision) · C = 기존 규칙 + 후보 컨트롤러 · D = 후보 규칙 + 후보 컨트롤러
//  L3·L5 평가 시드 900000~900049 완주 · 시나리오 벤치 12유형 × 시드 900000~900009(난이도 0.5, P3 기준선과 같은 조건)
//  node scripts/p13/expert-baseline.mjs → experiments/oss/P13/phase0/expert-baseline.json
import fs from 'node:fs';
import { DrivingEnv, pedalsToAccelNorm } from '../../src/rl/env.js';
import { nextSignal, expertAction } from '../../src/agents/expert.js';
import { generateScenario, TYPE_IDS } from '../../src/scenarios/generator.js';
import { CONFIG } from '../../src/config.js';
const COMF = 3.5, SAFE = 5.0, MAXB = CONFIG.vehicle.maxBrake, MAXA = CONFIG.vehicle.maxAccel, VMAX = CONFIG.vehicle.maxSpeed, RANGE = 70;
function physics({ v, d, yRem, hl }) { const dc = d + hl, req = (v * v) / (2 * Math.max(0.05, d)), tConst = v > 0.05 ? dc / v : Infinity, tUp = Math.max(0, (VMAX - v) / MAXA), dUp = v * tUp + 0.5 * MAXA * tUp * tUp, tMaxA = dc <= dUp ? (-v + Math.sqrt(v * v + 2 * MAXA * dc)) / MAXA : tUp + (dc - dUp) / VMAX, needA = yRem > 0 ? (2 * (dc - v * yRem)) / (yRem * yRem) : Infinity; return { req, needA, canStopComfort: req <= COMF, canStopSafe: req <= SAFE, canStopMax: req <= MAXB, canPassConst: tConst <= yRem, canPassMaxA: tMaxA <= yRem }; }
function cand(st) { const p = physics(st); if (p.canStopComfort) return 'stop'; if (p.canPassConst) return 'go'; if (p.canStopSafe) return 'stop'; if (p.canPassMaxA) return 'go'; return 'stop'; }
const yRemOf = (w, sig, car) => { const L = w.lights.L, loc = w.lights._local(sig.inter.id, car.route.path); return L.green + L.yellow - loc; };
const R1 = (w) => (sig, car) => (sig.state === 'yellow' ? cand({ v: car.v, d: sig.stopDist, yRem: Math.max(0, yRemOf(w, sig, car)), hl: car.hl }) : null);
const decNow = (rule, w, sig, car) => (sig.state === 'red' ? 'stop' : sig.state !== 'yellow' ? null : rule === 'R0' ? (sig.stopDist > (car.v * car.v) / (2 * COMF) ? 'stop' : 'go') : R1(w)(sig, car));
const toAct = (ex, v) => [ex.steer, pedalsToAccelNorm(ex.throttle, ex.brake, v)];
const K0 = (rule) => (env) => toAct(expertAction(env.world, env.ego, rule === 'R0' ? null : { lightDecision: R1(env.world) }), env.ego.v);
const K1 = (rule) => (env) => {
  const w = env.world, e = env.ego, base = expertAction(w, e, { lightDecision: () => 'go' }), ba = toAct(base, e.v), ns = env.nav ? nextSignal(w, e) : null;
  if (!ns || ns.stopDist <= -0.5 || ns.stopDist >= RANGE || ns.state === 'green') return ba;
  const dec = decNow(rule, w, ns, e), v = e.v, d = ns.stopDist;
  if (dec === 'stop') { const D = Math.min(MAXB, ((v * v) / (2 * Math.max(0.3, d - 0.5))) * 1.05); return [ba[0], Math.min(ba[1], -D / 7)]; }
  if (base.reason !== 'cruise' && base.reason !== 'curve' && base.reason !== 'turn' && ba[1] < 0) return ba;
  const p = physics({ v, d, yRem: Math.max(0.05, yRemOf(w, ns, e)), hl: e.hl }); return [ba[0], Math.max(0, Math.min(MAXA, Math.max(0, p.needA)) / 7, Math.min(MAXA / 7, 0.15))];
};
// K1L: 같은 판단의 기존 컨트롤러 출력 위에 P12 감속 수식을 겹침(정지 유지는 IDM 정지선 장애물이 담당, 판단 매 결정 재평가)
const K1L = (rule) => (env) => {
  const w = env.world, e = env.ego, k0 = expertAction(w, e, rule === 'R0' ? null : { lightDecision: R1(w) }), ka = toAct(k0, e.v), ns = env.nav ? nextSignal(w, e) : null;
  if (!ns || ns.stopDist <= -0.5 || ns.stopDist >= RANGE || ns.state === 'green') return ka;
  const dec = decNow(rule, w, ns, e), v = e.v, d = ns.stopDist;
  if (dec === 'stop') { const D = Math.min(MAXB, ((v * v) / (2 * Math.max(0.3, d - 0.5))) * 1.05); return [ka[0], Math.min(ka[1], -D / 7)]; }
  if (!['cruise', 'curve', 'turn', 'red light'].includes(k0.reason) && ka[1] < 0) return ka;
  const p = physics({ v, d, yRem: Math.max(0.05, yRemOf(w, ns, e)), hl: e.hl }); return [ka[0], Math.max(ka[1], Math.min(MAXA, Math.max(0, p.needA)) / 7, Math.min(MAXA / 7, 0.15))];
};
const ALL = { A: (env) => env.expertAct(), B: K0('R1'), C: K1('R0'), D: K1('R1'), C2: K1L('R0'), D2: K1L('R1') };
const SEL = (process.argv[2] || 'A,B,C,D').split(','), DRIVERS = Object.fromEntries(SEL.map((k) => [k, ALL[k]]));
const OUTF = `experiments/oss/P13/phase0/expert-baseline${process.argv[2] ? '-' + SEL.join('') : ''}.json`;
const res = { def: 'A 기존 전문가 · B 후보 규칙+기존 컨트롤러 · C/D 기존/후보 규칙+후보 컨트롤러(신호 없는 기본 행동 위) · C2/D2 기존/후보 규칙+계층형 후보 컨트롤러(기존 컨트롤러 위)', levels: {}, bench: {} };
for (const [k, drv] of Object.entries(DRIVERS)) {
  const L = {}; for (const lv of [3, 5]) { const reasons = {}; let ok = 0; for (let s = 0; s < 50; s++) { const env = new DrivingEnv(); env.reset(900000 + s, lv); let r; do r = env.step(drv(env)); while (!r.done && !r.truncated); if (r.info.reason) reasons[r.info.reason] = (reasons[r.info.reason] || 0) + 1; else ok++; } L[lv] = { ok, n: 50, reasons }; }
  const B = {}; let tot = 0; for (const t of TYPE_IDS) { let ok = 0; const reasons = {}; for (let s = 0; s < 10; s++) { const env = new DrivingEnv(); env.resetScenario(generateScenario(t, 900000 + s, 0.5)); let r; do r = env.step(drv(env)); while (!r.done && !r.truncated); if (r.info.reason) reasons[r.info.reason] = (reasons[r.info.reason] || 0) + 1; else ok++; } B[t] = { ok, n: 10, reasons }; tot += ok; }
  res.levels[k] = L; res.bench[k] = { total: tot, of: TYPE_IDS.length * 10, byType: B };
  console.log(k, `L3 ${L[3].ok}/50 ${JSON.stringify(L[3].reasons)} · L5 ${L[5].ok}/50 ${JSON.stringify(L[5].reasons)} · 시나리오 ${tot}/${TYPE_IDS.length * 10}`);
}
// A가 P3 기준선과 같은지
const P3 = JSON.parse(fs.readFileSync('experiments/oss/P3-scenario-bench-baseline.json', 'utf8')).models.expert;
res.benchA_equalsP3 = !res.bench.A ? null : Object.entries(P3).every(([t, v]) => res.bench.A.byType[t].ok === v.ok && JSON.stringify(res.bench.A.byType[t].reasons) === JSON.stringify(v.reasons));
fs.mkdirSync('experiments/oss/P13/phase0', { recursive: true }); fs.writeFileSync(OUTF, JSON.stringify(res, null, 1));
console.log('A = P3 기준선:', res.benchA_equalsP3);
