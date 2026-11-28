// P12 재출발 실패 분석 (학습 없음 · 저장 모델 결정론 재생 · 전문가는 평가·반사실 전용 · 모델·레이블·전문가 함수 불변)
//  대상: P11 stall-classification.json의 '미확인' 중 '정당 감속 후 미출발' 64건 (+ 조향 편차 비교용 156건 전체)
//  시점: iDecel(최종 감속 시작 = 마지막 속도 극대) · iStop(이후 처음 v<0.3, 없으면 v<1) · iClear(iStop 이후 전문가 종방향 > 0 이 5결정 연속되는 첫 시점)
//  입력 반사실(행동 1회 계산, 환경 불변): prevCmd 0 · prevAccel = 전문가 · 센서 그룹 → 같은 에피소드 정상 주행 평균 · 센서+prevCmd · 정지 상태 탐침
//   특이도 대조: 같은 에피소드에서 '정당한 정차'(v<0.3이고 전문가도 감속, 정체 판정 구간 밖) 상태에 같은 입력 반사실 적용
//  환경 반사실(iClear 상태를 행동 열 재생으로 재현, 10초): A 학생 · B 전문가 · C1 종방향만 전문가 1스텝 · Cn 종방향만 전문가 연속 · Crel 재출발(v≥2)까지 종방향 전문가 후 학생에 반환 · D1/Dn 조향만 전문가
//  node scripts/p12/restart-analysis.mjs → experiments/oss/P12/restart-analysis.json
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm, OBS_SEG, FRAME_N, STACK_N } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { expertAction, scanObstacles, nextSignal } from '../../src/agents/expert.js';
import { laneErrorNearest } from '../../src/ai/scenarios.js';
import { wrapAngle } from '../../src/util/math.js';

// 재출발 판정: v ≥ 1 m/s(환경의 정체 판정 기준)를 1초(15결정) 유지하거나 개입 시작 후 5m 이상 전진. 전문가는 정지 물체 옆을 제한 속도(최소 0.8 m/s)로 지나갈 수 있어 2 m/s 기준은 쓰지 않는다
const OUT = 'experiments/oss/P12/restart-analysis.json', HZ = 15, H = 10 * HZ, RESTART_V = 1, RESTART_HOLD = 15, RESTART_DIST = 5, DEG = 180 / Math.PI;
const P11 = JSON.parse(fs.readFileSync('experiments/oss/P11/stall-classification.json', 'utf8'));
const file = (n) => (n[0] === 'M' ? `experiments/oss/P9-verify/M-seed${n.slice(1)}/model.json` : `experiments/oss/P9-final/N-seed${n.slice(1)}/model.json`);
const isTarget = (c) => c.cls === 'unknown' && c.sub !== 'censored';
const SENS = { refl: [OBS_SEG.refl], lidar: [OBS_SEG.lidar], radar: [OBS_SEG.radar], light: [OBS_SEG.light] };
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x ?? null : Math.round(x * 1000) / 1000);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const headErr = (env) => { const w = env.world, ego = env.ego, net = w.network; if (net.isConnector(ego.route.path)) return null; const p = net.path(ego.route.path).pointAt(ego.s), tg = ego.route.dir < 0 ? p.heading + Math.PI : p.heading; return wrapAngle(ego.h - tg); };
const setDims = (z, a, b, val) => { for (let f = 0; f < STACK_N; f++) for (let j = a; j < b; j++) z[f * FRAME_N + j] = typeof val === 'function' ? val(f * FRAME_N + j) : val; };

function snapshotGT(env) {
  const w = env.world, ego = env.ego, ns = env.nav ? nextSignal(w, ego) : null, obs = [];
  for (const ob of scanObstacles(w, ego, 40)) obs.push({ kind: ob.kind, gap: r3(ob.gap), v: r3(ob.v ?? 0), vcap: r3(ob.vcap ?? null), broken: !!(ob.ref && (ob.ref.broken || ob.ref.dart)) });
  return { sig: ns ? { state: ns.state, d: r3(ns.stopDist) } : null, obstacles: obs.slice(0, 4) };
}
function rollout(model, seed, level, acts, iStart, mode, pi, norm) {
  const env = new DrivingEnv(); let o = env.reset(seed, level), r = null;
  for (let i = 0; i < iStart; i++) { r = env.step(acts[i]); o = r.obs; }
  const st0 = { x: env.ego.x, z: env.ego.z, v: env.ego.v };
  const nb = new Float32Array(OBS_N), out = { mode, restartT: null, end: null, minLaneAbs: null, maxLaneAbs: 0, steps: 0, sigCross: [], first: [], studentAfter: [] };
  let released = false, hold = 0, dist = 0;
  for (let s = 0; s < H; s++) {
    const pa = pi.forward(norm.apply(o, nb)), ea = env.expertAct(); let a;
    if (mode === 'A') a = [pa[0], pa[1]];
    else if (mode === 'B') a = [ea[0], ea[1]];
    else if (mode === 'C1') a = s === 0 ? [pa[0], ea[1]] : [pa[0], pa[1]];
    else if (mode === 'Cn') a = [pa[0], ea[1]];
    else if (mode === 'Crel') a = released ? [pa[0], pa[1]] : [pa[0], ea[1]];
    else if (mode === 'D1') a = s === 0 ? [ea[0], pa[1]] : [pa[0], pa[1]];
    else if (mode === 'Dn') a = [ea[0], pa[1]];
    if (s < 12) out.first.push({ s, pa: [r3(pa[0]), r3(pa[1])], ea: [r3(ea[0]), r3(ea[1])], applied: [r3(a[0]), r3(a[1])], prevAccelObs: r3(o[40]), prevSteerObs: r3(o[39]), v: r3(env.ego.v) });
    if (released && out.studentAfter.length < 45) out.studentAfter.push(r3(pa[1]));
    const ns0 = env.nav ? nextSignal(env.world, env.ego) : null;
    r = env.step(a); o = r.obs; out.steps++;
    const ns1 = env.nav ? nextSignal(env.world, env.ego) : null;
    if (ns0 && ns1 && ns0.inter.id === ns1.inter.id && ns0.stopDist + env.ego.hl > 0 && ns1.stopDist + env.ego.hl <= 0) out.sigCross.push(ns1.state);
    const le = env.world.network.isConnector(env.ego.route.path) ? null : Math.abs(laneErrorNearest(env.world, env.ego)); if (le !== null) out.maxLaneAbs = Math.max(out.maxLaneAbs, le);
    dist += Math.hypot(env.ego.x - (out._px ?? st0.x), env.ego.z - (out._pz ?? st0.z)); out._px = env.ego.x; out._pz = env.ego.z;
    hold = env.ego.v >= RESTART_V ? hold + 1 : 0;
    if (out.restartT === null && (hold >= RESTART_HOLD || dist >= RESTART_DIST)) { out.restartT = r3((s + 1) / HZ); if (mode === 'Crel') released = true; }
    if (r.done || r.truncated) { out.end = r.info.reason || 'truncated'; break; }
  }
  out.end ||= 'horizon'; out.maxLaneAbs = r3(out.maxLaneAbs); out.dist = r3(dist); delete out._px; delete out._pz; out.redCross = out.sigCross.includes('red'); out.state0 = st0;
  if (mode === 'Crel') out.studentKeepsGoing = released ? !['stall'].includes(out.end) && mean(out.studentAfter) > -0.05 : null;
  return out;
}

const res = { def: { restartRule: 'v≥1 m/s 1초 유지 또는 5m 전진', restartV: RESTART_V, horizonSec: H / HZ, clearRule: 'iStop 이후 전문가 종방향 > 0 이 5결정 연속되는 첫 시점' }, targets: [], jitter: null, specificity: null };
const jit = { normal: [], preBrake: [], stopped: [] };
const ctrlAll = { n: 0, flip: {} };
const byModel = {}; for (const c of P11.cases) (byModel[c.model] ||= []).push(c);
for (const [name, list] of Object.entries(byModel)) {
  const m = JSON.parse(fs.readFileSync(file(name), 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  for (const c of list) {
    const env = new DrivingEnv(); let o = env.reset(c.seed, c.level), r; const R = [], acts = [];
    do {
      const a = pi.forward(norm.apply(o, nb)), act = [a[0], a[1]], ea = env.expertAct(), ex = expertAction(env.world, env.ego), conn = env.world.network.isConnector(env.ego.route.path);
      R.push({ t: env.t, v: env.ego.v, le: conn ? null : laneErrorNearest(env.world, env.ego), he: headErr(env), conn, st: act[0], ac: act[1], est: ea[0], eac: ea[1], why: ex.reason, raw: Float32Array.from(o) });
      acts.push(act); r = env.step(act); o = r.obs;
    } while (!r.done && !r.truncated);
    const n = R.length, reproduced = r.info.reason === 'stall';
    // 조향 편차: 정상 주행(정체 판정 15초 전 이전, v>3, 직선로, 전문가 비제동) vs 최종 제동 전 10초 vs 정차 중
    let iDecel = n - 1; while (iDecel > 0 && R[iDecel].v >= 1) iDecel--; while (iDecel > 0 && R[iDecel - 1].v >= R[iDecel].v - 0.02) iDecel--;
    const tEnd = R[n - 1].t;
    const win = (pred) => { const xs = R.map((x, i) => ({ x, i })).filter(({ x, i }) => pred(x, i) && i > 0); if (xs.length < 15) return null; const d = xs.map(({ x }) => Math.abs(x.st - x.est)), ds = xs.map(({ x, i }) => Math.abs(x.st - R[i - 1].st)), de = xs.map(({ x, i }) => Math.abs(x.est - R[i - 1].est)); return { n: xs.length, rateGap02: d.filter((v) => v > 0.2).length / d.length, meanGap: mean(d), meanDeltaPolicy: mean(ds), meanDeltaExpert: mean(de) }; };
    const wn = win((x) => x.t < tEnd - 15 && x.v > 3 && !x.conn && x.eac > -0.05), wp = win((x, i) => i >= iDecel - 10 * HZ && i < iDecel), ws = win((x, i) => i >= iDecel && x.v < 0.5);
    if (wn) jit.normal.push({ model: name, ...wn }); if (wp) jit.preBrake.push({ model: name, ...wp }); if (ws) jit.stopped.push({ model: name, ...ws });
    if (!isTarget(c)) continue;
    // 시점
    let iStop = -1; for (let i = iDecel; i < n; i++) if (R[i].v < 0.3) { iStop = i; break; } if (iStop < 0) for (let i = iDecel; i < n; i++) if (R[i].v < 1) { iStop = i; break; }
    let iClear = null; for (let i = Math.max(0, iStop); i + 4 < n; i++) if ([0, 1, 2, 3, 4].every((k) => R[i + k].eac > 0)) { iClear = i; break; }
    const rec = { model: name, group: name[0], level: c.level, seed: c.seed, sub: c.sub, reproduced, tStall: r3(tEnd), times: { decel: r3(R[iDecel].t - tEnd), stop: iStop >= 0 ? r3(R[iStop].t - tEnd) : null, clear: iClear !== null ? r3(R[iClear].t - tEnd) : null } };
    if (iClear === null) { rec.cause = 'unidentified'; rec.why = '정지 후 전문가 종방향이 5결정 연속 양수가 되는 시점 없음'; res.targets.push(rec); continue; }
    const X = R[iClear];
    // 정상 주행 평균 관측(기준)
    const base = new Float64Array(OBS_N); let bn = 0; for (const x of R) if (x.t < tEnd - 15 && x.v > 3 && !x.conn && x.ac >= 0) { bn++; for (let j = 0; j < OBS_N; j++) base[j] += x.raw[j]; } for (let j = 0; j < OBS_N; j++) base[j] /= Math.max(1, bn);
    const accelOf = (z) => pi.forward(norm.apply(z, new Float32Array(OBS_N)))[1];
    const cfInput = (raw, eac) => {
      const v = {}, z0 = Float32Array.from(raw); v.orig = accelOf(z0);
      { const z = Float32Array.from(raw); setDims(z, 39, 41, 0); v.prevCmdZero = accelOf(z); }
      { const z = Float32Array.from(raw); setDims(z, 40, 41, eac); v.prevAccelExpert = accelOf(z); }
      if (bn) for (const [g, segs] of Object.entries(SENS)) { const z = Float32Array.from(raw); for (const [a, b] of segs) setDims(z, a, b, (j) => base[j]); v[g] = accelOf(z); }
      if (bn) { const z = Float32Array.from(raw); for (const segs of Object.values(SENS)) for (const [a, b] of segs) setDims(z, a, b, (j) => base[j]); v.allSensors = accelOf(z); setDims(z, 39, 41, 0); v.allSensorsPrevZero = accelOf(z); }
      return v;
    };
    const cf = cfInput(X.raw, X.eac); let standstill = null;
    if (bn) { const z = Float32Array.from(base); setDims(z, 37, 38, 0); setDims(z, 38, 39, 0); setDims(z, 39, 41, 0); standstill = accelOf(z); const z2 = Float32Array.from(base); standstill = { clearRoadStopped: r3(standstill), clearRoadMoving: r3(accelOf(z2)) }; }
    const flipped = (k) => cf[k] !== undefined && cf[k] > 0.05 && cf.orig <= 0.02;
    // 특이도 대조: 정당한 정차 상태
    const ctrl = []; for (let i = 0; i < Math.max(0, iDecel - 45); i += 3) { const x = R[i]; if (x.v < 0.3 && x.eac < -0.02) { const v = cfInput(x.raw, x.eac); if (v.orig <= 0.02) ctrl.push(v); } }
    for (const v of ctrl) { ctrlAll.n++; for (const k of Object.keys(v)) if (k !== 'orig' && v[k] > 0.05) ctrlAll.flip[k] = (ctrlAll.flip[k] || 0) + 1; }
    // 환경 반사실
    const roll = {}; for (const mode of ['A', 'B', 'C1', 'Cn', 'Crel', 'D1', 'Dn']) roll[mode] = rollout(name, c.seed, c.level, acts, iClear, mode, pi, norm);
    const replayOk = roll.A.state0.x === R[iClear] && false ? false : Object.values(roll).every((q) => q.state0.x === roll.A.state0.x && q.state0.v === roll.A.state0.v);
    // 원인 판별 (근거 플래그는 모두 기록, 1차 원인은 순서대로 첫 해당)
    const gt = (() => { const env2 = new DrivingEnv(); env2.reset(c.seed, c.level); for (let i = 0; i < iClear; i++) env2.step(acts[i]); return snapshotGT(env2); })();
    const flags = {
      hazardNotResolved: roll.B.restartT === null || ['collision', 'redlight'].includes(roll.B.end) || roll.B.redCross,
      laneSteer: (X.le !== null && Math.abs(X.le) > 0.5) || (X.he !== null && Math.abs(X.he) * DEG > 15),
      laneSteerCF: roll.Cn.restartT !== null && (['collision', 'departure', 'offroad', 'wrongway'].includes(roll.Cn.end)) && !['collision', 'departure', 'offroad', 'wrongway'].includes(roll.Dn.end),
      prevAccelLoop: flipped('prevAccelExpert') || flipped('prevCmdZero'),
      prevAccelLoopEnv: roll.C1.restartT !== null && roll.A.restartT === null,
      sensor: Object.keys(SENS).filter(flipped),
      weightSuppress: bn > 0 && !flipped('allSensorsPrevZero') && !flipped('prevAccelExpert') && !flipped('prevCmdZero') && Object.keys(SENS).every((g) => !flipped(g)) && standstill && standstill.clearRoadStopped <= 0.02,
    };
    let cause, why;
    if (!reproduced) { cause = 'unidentified'; why = '재생 결과가 정체가 아님'; }
    else if (flags.hazardNotResolved) { cause = 'hazard_not_resolved'; why = `전문가도 같은 상태에서 ${roll.B.restartT === null ? '10초 안에 재출발 못함' : `재출발 후 ${roll.B.end}`}`; }
    else if (flags.laneSteer && (flags.laneSteerCF || roll.Dn.restartT !== null && roll.A.restartT === null && roll.Cn.restartT === null)) { cause = 'lane_steer'; why = `iClear 시점 차선 오차 ${r3(X.le)}m · 방향 오차 ${r3(X.he === null ? null : X.he * DEG)}°, 조향 개입 결과와 일치`; }
    else if (flags.prevAccelLoop && !flags.sensor.length) { cause = 'prevAccel_feedback'; why = `prevAccel 입력만 바꾸면 정책 종방향 ${r3(cf.orig)} → ${r3(Math.max(cf.prevAccelExpert, cf.prevCmdZero))}`; }
    else if (flags.sensor.length && !flags.prevAccelLoop) { cause = 'sensor_not_recognizing_clear'; why = `센서 그룹 ${flags.sensor.join('+')} 정상화 시 가속 전환`; }
    else if (flags.weightSuppress) { cause = 'weights_suppress'; why = `입력 반사실 모두 비전환 · 정상 도로 관측에 속도 0을 넣은 탐침에서도 종방향 ${standstill.clearRoadStopped}`; }
    else { cause = 'unidentified'; why = flags.prevAccelLoop && flags.sensor.length ? `prevAccel과 센서(${flags.sensor.join('+')}) 반사실이 모두 전환 → 분리 불가` : '어느 기준에도 해당 없음'; }
    Object.assign(rec, { cause, why, flags, atClear: { v: r3(X.v), le: r3(X.le), headErrDeg: r3(X.he === null ? null : X.he * DEG), conn: X.conn, policy: { steer: r3(X.st), accel: r3(X.ac) }, expert: { steer: r3(X.est), accel: r3(X.eac), reason: X.why },
      obs: { refl: Array.from(X.raw.subarray(12, 28), r3), lidar: Array.from(X.raw.subarray(0, 12), r3), radar: Array.from(X.raw.subarray(31, 37), r3), light: Array.from(X.raw.subarray(28, 31), r3), speedObs: r3(X.raw[37]), yaw: r3(X.raw[38]), prevSteer: r3(X.raw[39]), prevAccel: r3(X.raw[40]), prevAccelOlderFrames: [r3(X.raw[FRAME_N + 40]), r3(X.raw[2 * FRAME_N + 40])] }, groundTruth: gt },
      inputCF: Object.fromEntries(Object.entries(cf).map(([k, v]) => [k, r3(v)])), standstill, controlN: ctrl.length, baselineN: bn, replayOk,
      envCF: Object.fromEntries(Object.entries(roll).map(([k, v]) => [k, { restartT: v.restartT, dist: v.dist, end: v.end, redCross: v.redCross, maxLaneAbs: v.maxLaneAbs, steps: v.steps, ...(k === 'Crel' ? { studentKeepsGoing: v.studentKeepsGoing, studentAccelAfterRelease: r3(mean(v.studentAfter)) } : {}), first: v.first.slice(0, k === 'C1' || k === 'D1' ? 6 : 3) }])) });
    res.targets.push(rec);
  }
  console.log(name, res.targets.filter((t) => t.model === name).map((t) => t.cause).join(','));
}
// 집계
const T = res.targets, tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});
const okT = T.filter((t) => t.envCF);
const cfSum = Object.fromEntries(['A', 'B', 'C1', 'Cn', 'Crel', 'D1', 'Dn'].map((k) => { const X = okT.map((t) => t.envCF[k]); const rs = X.filter((x) => x.restartT !== null); return [k, { n: X.length, restarted: rs.length, restartTimeMedian: rs.length ? r3(rs.map((x) => x.restartT).sort((a, b) => a - b)[Math.floor(rs.length / 2)]) : null, ends: tab(X, (x) => x.end), redCross: X.filter((x) => x.redCross).length, maxLaneAbsMedian: r3(X.map((x) => x.maxLaneAbs).sort((a, b) => a - b)[Math.floor(X.length / 2)]) }]; }));
const flipRate = (key) => { const X = okT.filter((t) => t.inputCF.orig <= 0.02); return { stalls: X.length ? X.filter((t) => t.inputCF[key] > 0.05).length / X.length : null, legitStops: ctrlAll.n ? (ctrlAll.flip[key] || 0) / ctrlAll.n : null }; };
res.specificity = { controlN: ctrlAll.n, byInput: Object.fromEntries(['prevCmdZero', 'prevAccelExpert', 'refl', 'lidar', 'radar', 'light', 'allSensors', 'allSensorsPrevZero'].map((k) => [k, flipRate(k)])) };
const jsum = (L) => ({ episodes: L.length, rateGap02: r3(mean(L.map((x) => x.rateGap02))), meanGap: r3(mean(L.map((x) => x.meanGap))), meanDeltaPolicy: r3(mean(L.map((x) => x.meanDeltaPolicy))), meanDeltaExpert: r3(mean(L.map((x) => x.meanDeltaExpert))) });
res.jitter = { normal: jsum(jit.normal), preBrake10s: jsum(jit.preBrake), stopped: jsum(jit.stopped), perEpisode: jit };
res.summary = { targets: T.length, reproduced: T.filter((t) => t.reproduced).length, byCause: tab(T, (t) => t.cause), byCauseGroup: { M: tab(T.filter((t) => t.group === 'M'), (t) => t.cause), N: tab(T.filter((t) => t.group === 'N'), (t) => t.cause) },
  flagCounts: { hazardNotResolved: okT.filter((t) => t.flags.hazardNotResolved).length, laneSteer: okT.filter((t) => t.flags.laneSteer).length, prevAccelLoop: okT.filter((t) => t.flags.prevAccelLoop).length, prevAccelLoopEnv: okT.filter((t) => t.flags.prevAccelLoopEnv).length, sensorAny: okT.filter((t) => t.flags.sensor.length).length, weightSuppress: okT.filter((t) => t.flags.weightSuppress).length },
  envCF: cfSum, replayAllOk: okT.every((t) => t.replayOk), timingMedian: { decel: r3(mean(T.map((t) => t.times.decel))), stop: r3(mean(T.filter((t) => t.times.stop !== null).map((t) => t.times.stop))), clear: r3(mean(T.filter((t) => t.times.clear !== null).map((t) => t.times.clear))) } };
fs.mkdirSync('experiments/oss/P12', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log(JSON.stringify({ summary: res.summary, specificity: res.specificity, jitter: { normal: res.jitter.normal, preBrake10s: res.jitter.preBrake10s, stopped: res.jitter.stopped } }, null, 1));
