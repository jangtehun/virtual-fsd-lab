// P11 황색·적신호 물리 분석 (학습 없음 · 결정론 추론 · 전문가는 평가·반사실 주행 전용)
//  P10 red-label-audit와 같은 모델·도로(L3·L5 × 900000~900049)·정의로 다시 주행하며,
//  (1) 결정 단위: 황색 '진행' 레이블 결정(P10: 전문가 303 · 학생 5,740 · 현 속도 적색 도달 1,888)을 그대로 재집계하고 실제 정지선 통과 결과와 연결
//  (2) 접근 단위: 교차로 접근마다 황색 첫 결정 시점의 거리·속도·남은 황색·편안/최대 제동 정지 거리·전문가 판단·실제 통과 시점·통과 시 신호
//  (3) 반사실: 같은 상태(행동 열을 그대로 재생해 상태 일치 확인)에서 전문가가 운전했을 때의 통과 결과
//  통과 판정은 world._checkSignals와 같다: 차량 중심(stopDist + hl)이 0 이하로 넘어가는 순간의 신호(결정 단위로 근사, 실제 종료 원인과 대조)
//  node scripts/p11/yellow-physics.mjs → experiments/oss/P11/yellow-physics.json
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal } from '../../src/agents/expert.js';
import { CONFIG } from '../../src/config.js';

const OUT = 'experiments/oss/P11/yellow-physics.json', LEVELS = [3, 5], N = 50, BASE = 900000, RANGE = 70, COMF = 3.5, MAXB = CONFIG.vehicle.maxBrake, MAXA = CONFIG.vehicle.maxAccel, LAG = 0.5;
const MODELS = [['expert', null], ['cand', 'public/models/ppo-l3-candidate.json'], ...[4, 5, 6, 7, 8, 9].map((s) => [`M${s}`, `experiments/oss/P9-verify/M-seed${s}/model.json`]), ...[4, 5, 6, 7, 8, 9].map((s) => [`N${s}`, `experiments/oss/P9-final/N-seed${s}/model.json`])];
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x ?? null : Math.round(x * 1000) / 1000);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const sigInfo = (env) => { const ns = env.nav ? nextSignal(env.world, env.ego) : null; if (!ns) return null; const L = env.world.lights.L, loc = env.world.lights._local(ns.inter.id, env.ego.route.path); return { ns, inter: ns.inter.id, d: ns.stopDist, cur: ns.stopDist + env.ego.hl, state: ns.state, sinceYellow: loc >= L.green ? loc - L.green : null, yRem: L.green + L.yellow - loc, L }; };
// 정지선 통과까지 추적: act(env, o) → 행동. 반환: 결과·통과 시각·통과 시 신호·최저 속도·종방향 명령 평균
function track(env, o, inter, act, maxSteps = 15 * 25) {
  let prevCur = null, minV = Infinity; const acc = [];
  for (let s = 0; s < maxSteps; s++) {
    const si = sigInfo(env); if (si && si.inter === inter) prevCur = si.cur;
    const a = act(env, o); acc.push(a[1]); const r = env.step(a); o = r.obs; minV = Math.min(minV, env.ego.v);
    const s2 = sigInfo(env);
    if (s2 && s2.inter === inter && prevCur !== null && prevCur > 0 && s2.cur <= 0) return { outcome: s2.state === 'red' ? 'crossRed' : `cross_${s2.state}`, tCross: env.t, minV, accelMean: mean(acc), steps: s + 1, envReason: r.info.reason || null };
    if (r.done || r.truncated) return { outcome: `end_${r.info.reason || 'trunc'}`, tCross: null, minV, accelMean: mean(acc), steps: s + 1, envReason: r.info.reason || null };
    if (!s2 || s2.inter !== inter) { if (prevCur !== null && prevCur <= 0.5) return { outcome: 'passed_unseen', tCross: env.t, minV, accelMean: mean(acc), steps: s + 1 }; return { outcome: 'lost', tCross: null, minV, accelMean: mean(acc), steps: s + 1 }; }
    if (env.ego.v < 0.3 && s2.cur > 0) return { outcome: 'stopped', tCross: null, minV, accelMean: mean(acc), steps: s + 1, stopGap: s2.d };
  }
  return { outcome: 'timeout', tCross: null, minV, accelMean: mean(acc) };
}
const res = { def: { levels: LEVELS, n: N, seeds: [BASE, BASE + N - 1], comfortDecel: COMF, maxBrake: MAXB, maxAccel: MAXA, reactionLag: LAG, yellow: CONFIG.lights.yellow, goRule: '전문가: 적색은 정지, 황색은 d > v²/(2·3.5)이면 정지 아니면 진행' }, models: {}, decisions: {}, approaches: [], tieOut: {} };
for (const [name, file] of MODELS) {
  const m = file ? JSON.parse(fs.readFileSync(file, 'utf8')) : null, pi = m ? policyFromJSON(m) : null, norm = m ? ObsNorm.fromJSON(m.obsNorm) : null, nb = new Float32Array(OBS_N);
  const polAct = pi ? (env, o) => { const a = pi.forward(norm.apply(o, nb)); return [a[0], a[1]]; } : (env) => env.expertAct();
  const D = (res.decisions[name] = { go: 0, goLateConstSpeed: 0, goStoppableMaxBrake: 0, goByApproachOutcome: {}, goLateByApproachOutcome: {} });
  const M = (res.models[name] = { approaches: 0, redCross: 0, envRedlightEnds: 0, replayMismatch: 0 });
  for (const lv of LEVELS) for (let s = 0; s < N; s++) {
    const env = new DrivingEnv(); let o = env.reset(BASE + s, lv), r; const acts = [], appr = new Map(); let k = 0; const decTags = [];
    do {
      const si = sigInfo(env), a = polAct(env, o);
      if (si && si.d > -0.5 && si.d < RANGE && (si.state === 'yellow' || si.state === 'red')) {
        const key = si.inter;
        if (si.state === 'yellow' && !appr.has(key)) {
          const v = env.ego.v, d = si.d, dC = (v * v) / (2 * COMF), dM = (v * v) / (2 * MAXB), dMl = dM + LAG * v, dCl = dC + LAG * v;
          const tClear = v > 0.1 ? d / v : Infinity, tClearMaxA = (-v + Math.sqrt(v * v + 2 * MAXA * Math.max(0, d))) / MAXA;
          appr.set(key, { model: name, level: lv, seed: BASE + s, inter: key, step: k, t: env.t, sinceYellow: si.sinceYellow, yRem: si.yRem, d, v,
            stopDistComfort: dC, stopDistMax: dM, stopDistMaxWithLag: dMl, stopDistComfortWithLag: dCl,
            physical: d > dCl ? 'comfortStop' : d > dMl ? 'maxBrakeStop' : 'cannotStop', canClearConstSpeed: tClear <= si.yRem, canClearMaxAccel: tClearMaxA <= si.yRem,
            expertDecision: d > dC ? 'stop' : 'go', expertAccel: env.expertAct()[1], policyAccel: a[1], x: env.ego.x, z: env.ego.z, ego: { x: env.ego.x, z: env.ego.z, v } });
        }
        if (si.state === 'yellow') {
          const v = env.ego.v, d = si.d, go = !(d > (v * v) / (2 * COMF));
          if (go && v > 0.5) { D.go++; const late = d / v > si.yRem; if (late) D.goLateConstSpeed++; if ((v * v) / (2 * Math.max(0.05, d)) <= MAXB) D.goStoppableMaxBrake++; decTags.push({ key, late }); }
        }
      }
      acts.push(a); r = env.step(a); o = r.obs; k++;
      // 접근별 실제 통과 판정
      const s2 = sigInfo(env);
      for (const [key, A] of appr) if (!A.actual) {
        if (s2 && s2.inter === key) { if (A._prev !== undefined && A._prev > 0 && s2.cur <= 0) A.actual = { outcome: s2.state === 'red' ? 'crossRed' : `cross_${s2.state}`, tCross: env.t }; else if (env.ego.v < 0.3 && s2.cur > 0 && !A.stoppedOnce) { A.stoppedOnce = { t: env.t, gap: s2.d }; } A._prev = s2.cur; }
        else if (A._prev !== undefined) { A.actual = { outcome: A._prev <= 0.5 ? 'passed_unseen' : 'lost', tCross: null }; }
        else A._prev = s2 && s2.inter === key ? s2.cur : undefined;
      }
    } while (!r.done && !r.truncated);
    for (const A of appr.values()) if (!A.actual) A.actual = { outcome: `end_${r.info.reason || 'trunc'}`, tCross: null };
    if (r.info.reason === 'redlight') M.envRedlightEnds++;
    for (const { key, late } of decTags) { const oc = appr.get(key).actual.outcome; D.goByApproachOutcome[oc] = (D.goByApproachOutcome[oc] || 0) + 1; if (late) D.goLateByApproachOutcome[oc] = (D.goLateByApproachOutcome[oc] || 0) + 1; }
    // 반사실: 같은 상태에서 전문가 운전 (행동 열 재생 → 상태 일치 확인)
    for (const A of appr.values()) {
      M.approaches++; if (A.actual.outcome === 'crossRed') M.redCross++;
      if (name !== 'expert') {
        const e2 = new DrivingEnv(); let o2 = e2.reset(A.seed, A.level); for (let i = 0; i < A.step; i++) { const rr = e2.step(acts[i]); o2 = rr.obs; }
        const match = e2.ego.x === A.ego.x && e2.ego.z === A.ego.z && e2.ego.v === A.ego.v; if (!match) M.replayMismatch++;
        A.expertCF = match ? track(e2, o2, A.inter, (env) => env.expertAct()) : { outcome: 'replay_mismatch' };
      }
      delete A._prev; delete A.ego; delete A.x; delete A.z;
      for (const kk of ['d', 'v', 'sinceYellow', 'yRem', 'stopDistComfort', 'stopDistMax', 'stopDistMaxWithLag', 'stopDistComfortWithLag', 'expertAccel', 'policyAccel', 't']) A[kk] = r3(A[kk]);
      if (A.actual.tCross !== null) A.actual.tCross = r3(A.actual.tCross); if (A.expertCF && A.expertCF.tCross) { A.expertCF.tCross = r3(A.expertCF.tCross); A.expertCF.minV = r3(A.expertCF.minV); A.expertCF.accelMean = r3(A.expertCF.accelMean); }
      res.approaches.push(A);
    }
  }
  console.log(name, JSON.stringify(D), JSON.stringify(M));
}
// 학생 위반 · 같은 상태 전문가 안전 사례와 원인 지표
const S = res.approaches.filter((a) => a.model !== 'expert'), E = res.approaches.filter((a) => a.model === 'expert');
const contrast = S.filter((a) => a.actual.outcome === 'crossRed' && a.expertCF && a.expertCF.outcome !== 'crossRed' && a.expertCF.outcome !== 'replay_mismatch');
const tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});
res.summary = {
  expertOwn: { approaches: E.length, byPhysical: tab(E, (a) => a.physical), byOutcome: tab(E, (a) => a.actual.outcome), byDecision: tab(E, (a) => a.expertDecision) },
  student: { approaches: S.length, byPhysical: tab(S, (a) => a.physical), byOutcome: tab(S, (a) => a.actual.outcome), redCrossByPhysical: tab(S.filter((a) => a.actual.outcome === 'crossRed'), (a) => a.physical), redCrossByExpertDecision: tab(S.filter((a) => a.actual.outcome === 'crossRed'), (a) => a.expertDecision), expertCFOutcome: tab(S, (a) => a.expertCF.outcome) },
  contrast: { n: contrast.length, byPhysical: tab(contrast, (a) => a.physical), byExpertDecision: tab(contrast, (a) => a.expertDecision), byExpertCF: tab(contrast, (a) => a.expertCF.outcome), canClearMaxAccel: contrast.filter((a) => a.canClearMaxAccel).length,
    policyAccelAtOnsetMean: r3(mean(contrast.map((a) => a.policyAccel))), expertAccelAtOnsetMean: r3(mean(contrast.map((a) => a.expertAccel))), studentBrakingAtOnset: contrast.filter((a) => a.policyAccel < -0.05).length,
    vMedian: r3(contrast.map((a) => a.v).sort((x, y) => x - y)[Math.floor(contrast.length / 2)]), dMedian: r3(contrast.map((a) => a.d).sort((x, y) => x - y)[Math.floor(contrast.length / 2)]) },
  replay: Object.fromEntries(Object.entries(res.models).map(([k, v]) => [k, v.replayMismatch])),
};
// 대조 사례의 학생 궤적 상세: 황색 시작~통과 구간의 종방향 명령·속도 (해당 에피소드만 재주행)
const detail = [];
for (const a of contrast) {
  const m = JSON.parse(fs.readFileSync(MODELS.find(([n]) => n === a.model)[1], 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  const env = new DrivingEnv(); let o = env.reset(a.seed, a.level), r; const ser = [];
  do { const si = sigInfo(env), act = pi.forward(norm.apply(o, nb)), ea = env.expertAct();
    if (env.t >= a.t - 1 && env.t <= (a.actual.tCross ?? a.t + 6) + 0.2) ser.push({ t: r3(env.t - a.t), v: r3(env.ego.v), d: si && si.inter === a.inter ? r3(si.d) : null, state: si && si.inter === a.inter ? si.state[0] : null, pa: r3(act[1]), ea: r3(ea[1]), lightObs: [r3(o[28]), r3(o[29]), r3(o[30])] });
    r = env.step([act[0], act[1]]); o = r.obs; } while (!r.done && !r.truncated && env.t <= (a.actual.tCross ?? a.t + 6) + 0.5);
  const after = ser.filter((x) => x.t >= 0), braked = after.some((x) => x.pa < -0.2), reacc = braked && after.some((x, i) => i > after.findIndex((y) => y.pa < -0.2) && x.pa > 0.1);
  const dvExp = a.expertCF.tCross !== null && a.expertCF.tCross !== undefined ? r3(a.actual.tCross - a.expertCF.tCross) : null;
  const pattern = !braked ? (mean(after.map((x) => x.pa)) < (mean(after.map((x) => x.ea)) ?? 0) - 0.1 ? 'no_brake_slower_than_expert' : 'no_brake_same_speed') : reacc ? 'brake_then_reaccelerate' : 'brake_insufficient';
  detail.push({ model: a.model, level: a.level, seed: a.seed, inter: a.inter, physical: a.physical, expertDecision: a.expertDecision, v: a.v, d: a.d, yRem: a.yRem, canClearConstSpeed: a.canClearConstSpeed, canClearMaxAccel: a.canClearMaxAccel, studentCross: a.actual.tCross, expertCF: a.expertCF, arrivalLagVsExpert: dvExp, pattern,
    policyAccelMean: r3(mean(after.map((x) => x.pa))), expertLabelMean: r3(mean(after.map((x) => x.ea))), minV: r3(Math.min(...after.map((x) => x.v))), lightObsYellowMean: r3(mean(after.filter((x) => x.state === 'y').map((x) => x.lightObs[2]))), series: ser.filter((_, i) => i % 3 === 0) });
}
res.contrastCases = detail; res.summary.contrast.byPattern = tab(detail, (d) => d.pattern); res.summary.contrast.arrivalLagMedian = r3(detail.map((d) => d.arrivalLagVsExpert).filter((x) => x !== null).sort((x, y) => x - y)[Math.floor(detail.length / 2)]);
// P10 결정 수 대조
res.tieOut = { p10: { expertGo: 303, studentGo: 5740, studentGoLate: 1888 }, p11: { expertGo: res.decisions.expert.go, studentGo: Object.entries(res.decisions).filter(([k]) => k !== 'expert').reduce((s, [, v]) => s + v.go, 0), studentGoLate: Object.entries(res.decisions).filter(([k]) => k !== 'expert').reduce((s, [, v]) => s + v.goLateConstSpeed, 0) } };
const agg = (f) => Object.entries(res.decisions).filter(([k]) => k !== 'expert').reduce((o, [, v]) => { for (const [kk, n] of Object.entries(v[f])) o[kk] = (o[kk] || 0) + n; return o; }, {});
res.tieOut.studentGoByActualOutcome = agg('goByApproachOutcome'); res.tieOut.studentGoLateByActualOutcome = agg('goLateByApproachOutcome'); res.tieOut.expertGoByActualOutcome = res.decisions.expert.goByApproachOutcome;
fs.mkdirSync('experiments/oss/P11', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(res));
console.log(JSON.stringify({ tieOut: res.tieOut, summary: res.summary }, null, 1));
