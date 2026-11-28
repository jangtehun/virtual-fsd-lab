// P9 사후 분석 전용 (학습·가중치 변경 없음): 저장된 모델로 블라인드 평가를 '그대로' 다시 돌리며 진단 정보를 기록
//  - 행동은 평가와 똑같이 정책 μ만 사용. 전문가 행동·L3 후보 행동·정답 상태는 '기록만' 하고 주행에 쓰지 않음
//  - 결과가 원래 평가(results.json)와 같아야 기록이 유효함 → 에피소드별 결과 일치 여부를 함께 저장
//  node scripts/postmortem/trace-eval.mjs <출력.json> <이름=모델.json> ...
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm, OBS_SEG } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal, scanObstacles } from '../../src/agents/expert.js';
import { laneErrorNearest, laneIndexNearest } from '../../src/ai/scenarios.js';

const [out, ...specs] = process.argv.slice(2), LEVELS = [2, 3, 5], N = 50, WIN = 45;
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), candPi = policyFromJSON(cand), candNorm = ObsNorm.fromJSON(cand.obsNorm);
const r3 = (x) => (x === null || x === undefined ? null : Math.round(x * 1000) / 1000);
function snapshot(env, o, a, nb) {
  const w = env.world, ego = env.ego, net = w.network, conn = net.isConnector(ego.route.path);
  const ns = env.nav ? nextSignal(w, ego) : null, ea = env.expertAct(), ca = candPi.forward(candNorm.apply(o, new Float32Array(OBS_N)));
  let sinceRed = null, sinceYellow = null;
  if (ns) { const L = w.lights.L, loc = w.lights._local(ns.inter.id, ego.route.path); if (loc >= L.green + L.yellow) sinceRed = loc - L.green - L.yellow; if (loc >= L.green) sinceYellow = loc - L.green; }
  let lead = null; for (const ob of scanObstacles(w, ego, 60)) if (ob.kind === 'car' || ob.kind === 'ped') { if (!lead || ob.gap < lead.gap) lead = { kind: ob.kind, gap: ob.gap, v: ob.v || 0 }; }
  const p = conn ? null : net.path(ego.route.path), curv = p ? p.curvatureAt(ego.s) : null;
  return {
    t: r3(env.t), v: r3(ego.v), accel: r3(ego.accel), steerAngle: r3(ego.steerAngle), act: [r3(a[0]), r3(a[1])], expert: [r3(ea[0]), r3(ea[1])], cand: [r3(ca[0]), r3(ca[1])],
    light: Array.from(o.subarray(OBS_SEG.light[0], OBS_SEG.light[1]), r3), reflNear: r3(o.subarray(12, 22).reduce((x, y) => x + y, 0) / 10), reflNearMax: r3(Math.max(...o.subarray(12, 22))), speedObs: r3(o[37]),
    sig: ns ? { state: ns.state, stopDist: r3(ns.stopDist), sinceRed: r3(sinceRed), sinceYellow: r3(sinceYellow) } : null,
    laneErr: conn ? null : r3(laneErrorNearest(w, ego)), onConn: conn, laneMismatch: conn ? false : ego.route.lane !== laneIndexNearest(w, ego), turnCmd: env.nav ? env.nav.turnCmd : 0, curvature: r3(curv), lead,
  };
}
const res = { levels: LEVELS, n: N, models: {} };
for (const sp of specs) {
  const [name, file] = sp.split('='), m = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  const R = (res.models[name] = { file, levels: {} });
  for (const lv of LEVELS) {
    const env = new DrivingEnv(), eps = [];
    for (let s = 0; s < N; s++) {
      let o = env.reset(900000 + s, lv), r; const ring = []; let hardBrake = 0, stopT = 0, steps = 0, maxAbsLane = 0, laneSum = 0, laneN = 0;
      do {
        const a = pi.forward(norm.apply(o, nb)), act = [a[0], a[1]];
        ring.push(snapshot(env, o, act, nb)); if (ring.length > WIN) ring.shift();
        r = env.step(act); o = r.obs; steps++;
        if ((env.ego.accel ?? 0) < -4) hardBrake++; if (env.ego.v < 0.5) stopT += env.dt * env.sub;
        if (!env.world.network.isConnector(env.ego.route.path)) { const e = Math.abs(laneErrorNearest(env.world, env.ego)); maxAbsLane = Math.max(maxAbsLane, e); if (env.ego.v > 1) { laneSum += e; laneN++; } }
      } while (!r.done && !r.truncated);
      const sm = env.summary();
      const ep = { seed: 900000 + s, reason: r.info.reason || null, dist: r3(sm.dist), time: r3(sm.time), hardBrakePerMin: r3(hardBrake / Math.max(1e-6, sm.time / 60)), stopSec: r3(stopT), maxLaneErr: r3(maxAbsLane), signals: sm.signals, turns: sm.turns };
      if (ep.reason) ep.window = ring;   // 실패 직전 3초(45결정) 전체 기록
      eps.push(ep);
    }
    R.levels[lv] = eps;
    console.log(`${name} L${lv}: 완주 ${eps.filter((e) => !e.reason).length}/${N} · ${JSON.stringify(eps.reduce((m, e) => { if (e.reason) m[e.reason] = (m[e.reason] || 0) + 1; return m; }, {}))}`);
  }
}
fs.writeFileSync(out, JSON.stringify(res));
