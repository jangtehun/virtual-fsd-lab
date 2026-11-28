// P11 정체 발생 순서 분석 (학습 없음 · 결정론 추론 재주행 · 전문가 출력은 기록만)
//  대상: P10 stall-analysis.json의 M·N 정체 에피소드(같은 모델·레벨·시드를 그대로 재주행 — 결과 일치 확인)
//  시점 정의(정체 판정 시각 T에서 거꾸로):
//   iStop  : 마지막 연속 저속(v<1) 구간의 시작
//   iBrake : iStop 직전까지 이어지는 '정책 종방향 비양수(≤0.02)' 연속 구간의 시작 = 최종 제동 시작
//   iSpeed : iStop 직전 마지막 속도 극대점 = 감속 시작
//   iDiv   : iStop까지 (전문가 종방향 − 정책 종방향) > 0.3 이 이어지는 구간의 시작 (2결정 공백 허용)
//   iLane  : iBrake 이전 10초 안에서 |차선 오차| > 0.5m 이 처음 나타난 시점
//   iSteer : iBrake 이전 10초 안에서 |정책 조향 − 전문가 조향| > 0.2 가 처음 나타난 시점
//  분류(우선순위 순):
//   A : iLane이 있고(제동 시작 전 10초 안 차선 오차 > 0.5m) 제동 시작 시점까지 복구(|e|<0.2) 되지 않음
//   C : A가 아니고, 제동 시작 직후 5결정에서 관측 한 그룹을 같은 에피소드의 정상 주행 평균으로 바꾸면 정책 종방향이 양수(>0.05)로 바뀜
//   B : A·C가 아니고, 제동 시작 시점 전문가는 가속(>0.1) — 차선 오차·특정 관측 그룹으로 설명되지 않는 과잉 제동
//   미확인 : 제동 시작이 기록 창(40초) 밖, 또는 제동 시작 시점 전문가도 제동(정당한 감속 뒤 미출발 — 원인 판별 불가)
//  node scripts/p11/stall-sequence.mjs → experiments/oss/P11/stall-sequence.json
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm, OBS_SEG, FRAME_N, STACK_N } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { expertAction, scanObstacles } from '../../src/agents/expert.js';
import { laneErrorNearest } from '../../src/ai/scenarios.js';

const OUT = 'experiments/oss/P11/stall-sequence.json', WIN = 600, HZ = 15;
const P10 = JSON.parse(fs.readFileSync('experiments/oss/P10/stall-analysis.json', 'utf8'));
const file = (n) => (n[0] === 'M' ? `experiments/oss/P9-verify/M-seed${n.slice(1)}/model.json` : `experiments/oss/P9-final/N-seed${n.slice(1)}/model.json`);
const GROUPS = { lidar: [OBS_SEG.lidar], refl: [OBS_SEG.refl], light: [OBS_SEG.light], radar: [OBS_SEG.radar], speed: [[37, 38]], yaw: [[38, 39]], prevCmd: [[39, 41]], nav: [OBS_SEG.nav], allSensors: [OBS_SEG.lidar, OBS_SEG.refl, OBS_SEG.light, OBS_SEG.radar] };
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x ?? null : Math.round(x * 1000) / 1000);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const targets = P10.stalls.filter((s) => s.group === 'M' || s.group === 'N');
const byModel = {}; for (const s of targets) (byModel[s.model] ||= []).push(s);
const cases = [];
for (const [name, list] of Object.entries(byModel)) {
  const m = JSON.parse(fs.readFileSync(file(name), 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  for (const sc of list) {
    const env = new DrivingEnv(); let o = env.reset(sc.seed, sc.level), r; const ring = []; const base = { sum: new Float64Array(OBS_N), sq: new Float64Array(OBS_N), n: 0 }; let k = 0;
    do {
      const x = norm.apply(o, nb), a = pi.forward(x), act = [a[0], a[1]], w = env.world, ego = env.ego, ea = env.expertAct(), ex = expertAction(w, ego), conn = w.network.isConnector(ego.route.path);
      let lead = null; for (const ob of scanObstacles(w, ego, 40)) if (ob.kind === 'car' || ob.kind === 'ped') { if (!lead || ob.gap < lead.gap) lead = ob.gap; }
      ring.push({ k, t: env.t, v: ego.v, le: conn ? null : laneErrorNearest(w, ego), conn, st: act[0], ac: act[1], est: ea[0], eac: ea[1], why: ex.reason, lead, raw: Float32Array.from(o) });
      if (ring.length > WIN) { const old = ring.shift(); if (old.v > 3 && !old.conn && old.ac >= 0) { base.n++; for (let i = 0; i < OBS_N; i++) { base.sum[i] += old.raw[i]; base.sq[i] += old.raw[i] ** 2; } } }
      r = env.step(act); o = r.obs; k++;
    } while (!r.done && !r.truncated);
    const reproduced = r.info.reason === 'stall';
    // 기준 관측: 같은 에피소드 창 이전의 정상 주행(v>3·직선로·정책 비제동) 평균. 부족하면 창 안 iBrake 이전 정상 주행으로 보충
    const n = ring.length, R = ring, find = (from, pred) => { for (let i = from; i >= 0; i--) if (!pred(R[i], i)) return i + 1; return 0; };
    const iStop = find(n - 1, (x) => x.v < 1), cens = (i) => i === 0;
    const iBrake = find(iStop - 1, (x) => x.ac <= 0.02);
    let iSpeed = Math.max(0, iStop - 1); while (iSpeed > 0 && R[iSpeed - 1].v >= R[iSpeed].v - 0.02) iSpeed--;
    let iDiv = iStop, gap = 0; for (let i = iStop - 1; i >= 0; i--) { if (R[i].eac - R[i].ac > 0.3) { iDiv = i; gap = 0; } else if (++gap > 2) break; }
    const lo = Math.max(0, iBrake - 10 * HZ);
    let iLane = null; for (let i = lo; i <= iBrake; i++) if (R[i].le !== null && Math.abs(R[i].le) > 0.5) { iLane = i; break; }
    let recovered = false; if (iLane !== null) for (let i = iLane; i <= iBrake; i++) if (R[i].le !== null && Math.abs(R[i].le) < 0.2) recovered = true;
    let iSteer = null; for (let i = lo; i <= iBrake; i++) if (Math.abs(R[i].st - R[i].est) > 0.2) { iSteer = i; break; }
    if (base.n < 30) for (let i = 0; i < Math.max(0, iBrake - 30); i++) { const x = R[i]; if (x.v > 3 && !x.conn && x.ac >= 0) { base.n++; for (let j = 0; j < OBS_N; j++) { base.sum[j] += x.raw[j]; base.sq[j] += x.raw[j] ** 2; } } }
    const bm = Float32Array.from(base.sum, (s) => s / Math.max(1, base.n)), bsd = Float32Array.from(base.sq, (s, j) => Math.sqrt(Math.max(1e-8, s / Math.max(1, base.n) - bm[j] ** 2)));
    // 반사실: 제동 시작 직후 5결정에서 관측 그룹을 기준 평균으로 교체 (3프레임 모두)
    const cf = {}; let idx = []; for (let i = iBrake; i < Math.min(iStop, iBrake + 5); i++) idx.push(i);
    const accelWith = (rep, I = idx) => mean(I.map((i) => { const z = Float32Array.from(R[i].raw); if (rep) for (const [a, b] of rep) for (let f = 0; f < STACK_N; f++) for (let j = a; j < b; j++) z[f * FRAME_N + j] = bm[f * FRAME_N + j]; return pi.forward(norm.apply(z, new Float32Array(OBS_N)))[1]; }));
    const orig = idx.length && base.n ? accelWith(null) : null;
    if (orig !== null) for (const [g, segs] of Object.entries(GROUPS)) cf[g] = r3(accelWith(segs));
    const flips = Object.entries(cf).filter(([g, v]) => g !== 'allSensors' && v > 0.05 && orig <= 0.02).map(([g]) => g);
    // 특이도 대조: 같은 에피소드의 '정당한 제동 시작'(정책·전문가 모두 감속 시작, v>3, 정체 3초 전 이전) 시점에 같은 반사실을 적용했을 때의 전환
    const ctrl = []; if (base.n) for (let i = 1; i < Math.max(0, iBrake - 45); i++) { const p = R[i - 1], x = R[i]; if (p.ac > 0.02 && x.ac <= 0.02 && x.eac < -0.05 && x.v > 3) { const I = [i, i + 1, i + 2, i + 3, i + 4].filter((j) => j < iBrake); const o0 = accelWith(null, I); if (o0 <= 0.02) ctrl.push(Object.fromEntries(Object.entries(GROUPS).map(([g, sg]) => [g, accelWith(sg, I) > 0.05]))); } }
    // 이상값: 제동 시작 시점 최신 프레임에서 기준 대비 |z| > 3 인 차원
    const anomalies = base.n ? Array.from({ length: FRAME_N }, (_, j) => ({ j, z: (R[iBrake].raw[j] - bm[j]) / bsd[j] })).filter((d) => Math.abs(d.z) > 3).sort((a, b) => Math.abs(b.z) - Math.abs(a.z)).slice(0, 6).map((d) => ({ dim: d.j, seg: Object.entries(OBS_SEG).find(([, [a, b]]) => d.j >= a && d.j < b)[0], z: r3(d.z) })) : [];
    const atB = R[iBrake];
    let cls, why;
    if (!reproduced) { cls = 'unverified'; why = '재주행 결과가 정체가 아님'; }
    else if (cens(iBrake)) { cls = 'unknown'; why = '최종 제동 시작이 40초 기록 창 밖'; }
    else if (iLane !== null && !recovered) { cls = 'A'; why = `제동 ${((iBrake - iLane) / HZ).toFixed(1)}초 전 차선 오차 > 0.5m, 제동 시작까지 미복구`; }
    else if (flips.length) { cls = 'C'; why = `관측 그룹 ${flips.join('+')} 정상화 시 가속으로 전환`; }
    else if (atB.eac > 0.1) { cls = 'B'; why = '차선 오차 작고 단일 관측 그룹으로 설명 안 됨, 전문가는 가속'; }
    else { cls = 'unknown'; why = `제동 시작 시점 전문가도 감속(${atB.why}) — 정당한 감속 뒤 미출발, 최초 원인 판별 불가`; }
    const ev = [['lane>0.5m', iLane], ['steerDiff>0.2', iSteer], ['speedDrop', iSpeed], ['brake', iBrake], ['expertGap>0.3', iDiv < iStop ? iDiv : null], ['v<1', iStop], ['stall', n - 1]].filter(([, i]) => i !== null).sort((a, b) => a[1] - b[1]);
    const T = R[n - 1].t;
    cases.push({ model: name, group: name[0], level: sc.level, seed: sc.seed, reproduced, cls, why, p10ctx: sc.ctx,
      order: ev.map(([e]) => e).join(' → '), times: Object.fromEntries(ev.map(([e, i]) => [e, r3(R[i].t - T)])),
      atBrake: { v: r3(atB.v), le: r3(atB.le), policyAccel: r3(atB.ac), expertAccel: r3(atB.eac), expertReason: atB.why, policySteer: r3(atB.st), expertSteer: r3(atB.est), lead: r3(atB.lead), conn: atB.conn },
      maxLaneErr10sBeforeBrake: r3(Math.max(0, ...R.slice(lo, iBrake + 1).map((x) => Math.abs(x.le ?? 0)))), laneRecoveredBeforeBrake: iLane !== null ? recovered : null,
      counterfactual: { baseN: base.n, origAccel: r3(orig), byGroup: cf, flips }, control: { n: ctrl.length, flipsByGroup: Object.fromEntries(Object.keys(GROUPS).map((g) => [g, ctrl.filter((c) => c[g]).length])) }, anomalies,
      series: R.filter((_, i) => i % 5 === 0 || i === iBrake).map((x) => [r3(x.t - T), r3(x.v), r3(x.le), r3(x.st), r3(x.est), r3(x.ac), r3(x.eac)]) });
  }
  console.log(name, cases.filter((c) => c.model === name).map((c) => c.cls).join(''));
}
const tally = (g) => { const X = cases.filter((c) => !g || c.group === g); return Object.fromEntries(['A', 'B', 'C', 'unknown', 'unverified'].map((k) => [k, X.filter((c) => c.cls === k).length])); };
const cGroups = {}; for (const c of cases.filter((c) => c.cls === 'C')) for (const f of c.counterfactual.flips) cGroups[f] = (cGroups[f] || 0) + 1;
const flipAll = {}; for (const c of cases) for (const f of c.counterfactual.flips) flipAll[f] = (flipAll[f] || 0) + 1;
const orders = {}; for (const c of cases) orders[c.order] = (orders[c.order] || 0) + 1;
const med = (a) => { a = a.filter((x) => x !== null && x !== undefined).sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : null; };
const timing = Object.fromEntries(['lane>0.5m', 'steerDiff>0.2', 'speedDrop', 'brake', 'expertGap>0.3', 'v<1'].map((e) => [e, { n: cases.filter((c) => c.times[e] !== undefined).length, medianSecBeforeStall: med(cases.map((c) => c.times[e])) }]));
const ctrlAll = { n: 0, flips: {} }; for (const c of cases) { ctrlAll.n += c.control.n; for (const [g, k] of Object.entries(c.control.flipsByGroup)) ctrlAll.flips[g] = (ctrlAll.flips[g] || 0) + k; }
const stallFlipRate = Object.fromEntries(Object.keys(GROUPS).map((g) => [g, cases.filter((c) => c.counterfactual.byGroup[g] > 0.05 && c.counterfactual.origAccel <= 0.02).length / Math.max(1, cases.filter((c) => c.counterfactual.origAccel !== null && c.counterfactual.origAccel <= 0.02).length)]));
const ctrlFlipRate = Object.fromEntries(Object.entries(ctrlAll.flips).map(([g, k]) => [g, ctrlAll.n ? k / ctrlAll.n : null]));
const res = { specificity: { stallOnsetFlipRate: stallFlipRate, legitBrakeOnsetFlipRate: ctrlFlipRate, controlN: ctrlAll.n }, def: '스크립트 머리말 참조', n: cases.length, reproduced: cases.filter((c) => c.reproduced).length, tally: { all: tally(), M: tally('M'), N: tally('N') }, cSubgroups: cGroups, flipsAnyClass: flipAll, timing, orders: Object.fromEntries(Object.entries(orders).sort((a, b) => b[1] - a[1]).slice(0, 15)), cases };
fs.mkdirSync('experiments/oss/P11', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(res));
console.log(JSON.stringify(res.specificity)); console.log(JSON.stringify({ n: res.n, reproduced: res.reproduced, tally: res.tally, cSubgroups: cGroups, flipsAnyClass: flipAll, timing }, null, 1));
