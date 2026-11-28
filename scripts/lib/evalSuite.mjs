// 공통 블라인드 평가 (챔피언 · PPO 0회 대조군 · 새 모델을 같은 조건으로)
//  시드 900000 ~ 900000+n-1 (학습 시드 1~800000과 분리), 결정론 μ, 교관·전문가 조종 OFF
//  전문가 함수는 '정체' 채점에만 쓰이며 행동 결정에는 쓰이지 않는다.
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N } from '../../src/rl/obs.js';

export const EVAL_BASE = 900000;
export const LEVEL_NAME = { 1: 'L1 코스', 2: 'L2 코스+NPC', 3: 'L3 학습 도시', 5: 'L5 미학습 도시' };

export function evalLevel(pi, norm, level, n = 50, base = EVAL_BASE) {
  const env = new DrivingEnv(), nb = new Float32Array(OBS_N), eps = [];
  for (let s = 0; s < n; s++) {
    let o = env.reset(base + s, level), r;
    do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
    const m = env.summary();
    eps.push({ seed: base + s, reason: r.info.reason || null, dist: m.dist, time: m.time, laneErr: m.laneErr, signals: m.signals, turns: m.turns, turnMiss: m.turnMiss, arrivals: m.arrivals });
  }
  return summarize(eps, level);
}

export function summarize(eps, level) {
  const n = eps.length, cnt = (k) => eps.filter((e) => e.reason === k).length;
  const red = cnt('redlight'), sig = eps.reduce((a, e) => a + e.signals, 0);
  const lanes = eps.filter((e) => e.laneErr !== null).map((e) => e.laneErr);
  const reasons = {}; for (const e of eps) if (e.reason) reasons[e.reason] = (reasons[e.reason] || 0) + 1;
  const city = level >= 3;
  return {
    level, n, completion: eps.filter((e) => !e.reason).length / n,
    collisionRate: cnt('collision') / n, departureRate: (cnt('departure') + cnt('offroad')) / n,
    redViolRate: red / Math.max(1, sig + red), redViol: red, signalCrossings: sig + red,
    turnViol: eps.reduce((a, e) => a + e.turnMiss, 0), turnTotal: eps.reduce((a, e) => a + e.turns + e.turnMiss, 0),
    avgSpeedKmh: (eps.reduce((a, e) => a + e.dist, 0) / Math.max(1e-6, eps.reduce((a, e) => a + e.time, 0))) * 3.6,
    meanDist: eps.reduce((a, e) => a + e.dist, 0) / n, worstDist: Math.min(...eps.map((e) => e.dist)),
    laneErrCm: lanes.length ? (lanes.reduce((a, b) => a + b, 0) / lanes.length) * 100 : null,
    arrivalRate: city ? eps.filter((e) => e.arrivals > 0).length / n : null, arrivals: city ? eps.reduce((a, e) => a + e.arrivals, 0) : null,
    reasons, outcomes: eps.map((e) => (e.reason ? 0 : 1)),
  };
}

export function evalSuite(pi, norm, levels = [3, 5, 1, 2], n = 50, base = EVAL_BASE) {
  const out = {}; for (const lv of levels) out[lv] = evalLevel(pi, norm, lv, n, base); return out;
}

const p = (x) => (x === null ? '-' : (x * 100).toFixed(0) + '%');
export function fmtRow(r) {
  return `완주 ${p(r.completion)} · 충돌 ${p(r.collisionRate)} · 차선/도로 이탈 ${p(r.departureRate)} · 신호위반 ${r.redViol}/${r.signalCrossings}(${p(r.redViolRate)}) · 회전위반 ${r.turnViol}/${r.turnTotal} · 평균속도 ${r.avgSpeedKmh.toFixed(1)}km/h · 평균 ${r.meanDist.toFixed(0)}m(최저 ${r.worstDist.toFixed(0)}m) · 차선오차 ${r.laneErrCm === null ? '-' : r.laneErrCm.toFixed(1) + 'cm'} · 목적지 도달 ${p(r.arrivalRate)} · ${JSON.stringify(r.reasons)}`;
}
