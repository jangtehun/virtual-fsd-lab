// ============================================================================
//  V3 PPO 브라우저 관전·평가 (8단계)
//  - loadPPOModel: public/models/*.json (Actor + ObsNorm)만 불러옴. 전문가·특권 상태는 쓰지 않는다
//  - PPOWatch: DrivingEnv를 실시간 배속으로 진행하며 3D 화면에 같은 월드를 보여 줌 (블라인드 시드 900000~ 순서대로)
//  - PPOEvaluator: 화면을 멈추지 않도록 시간 조각(약 12ms)으로 나눠 블라인드 50시드 결정론 평가
//  행동은 항상 정책 평균 μ (교관 OFF). 채점(완주·위반 판정)만 시뮬레이터 정답을 쓴다.
// ============================================================================
import { DrivingEnv, LEVELS } from './env.js';
import { OBS_N, ObsNorm, OBS_SEG } from './obs.js';
import { policyFromJSON } from './ppo.js';
import { laneErrorNearest } from '../ai/scenarios.js';

export const PPO_MODELS = {
  champion: { url: 'models/ppo-champion.json', label: 'PPO 챔피언' },
  l3: { url: 'models/ppo-l3-candidate.json', label: 'L3 후보 (통과 기준 미달)' },
};
export const EVAL_BASE = 900000;
export const REASON_KO = { collision: '충돌', offroad: '도로 이탈', wrongway: '역주행', redlight: '신호 위반', departure: '차선 이탈', stall: '정체', turnmiss: '회전 위반' };

export async function loadPPOModel(key) {
  const M = PPO_MODELS[key] || PPO_MODELS.champion;
  const res = await fetch(M.url, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`${M.label} 파일을 불러오지 못했습니다 (${res.status})`);
  const o = await res.json();
  return { key, label: M.label, pi: policyFromJSON(o), norm: ObsNorm.fromJSON(o.obsNorm), meta: o };
}

function newTally() { return { n: 0, ok: 0, reasons: {}, dist: 0, signals: 0, red: 0, turns: 0, turnMiss: 0, collisions: 0, lane: 0, laneN: 0 }; }
function addRun(T, r) {
  T.n++; if (!r.reason) T.ok++; else T.reasons[r.reason] = (T.reasons[r.reason] || 0) + 1;
  T.dist += r.dist; T.signals += r.signals; T.turns += r.turns; T.turnMiss += r.turnMiss;
  if (r.reason === 'redlight') T.red++; if (r.reason === 'collision') T.collisions++;
  if (r.laneErr !== null) { T.lane += r.laneErr; T.laneN++; }
}
export function tallySummary(T) {
  return {
    n: T.n, ok: T.ok, completion: T.n ? T.ok / T.n : 0, meanDist: T.n ? T.dist / T.n : 0, reasons: T.reasons,
    redViolRate: T.signals + T.red ? T.red / (T.signals + T.red) : 0, redViol: T.red, signals: T.signals + T.red,
    turnViolRate: T.turns + T.turnMiss ? T.turnMiss / (T.turns + T.turnMiss) : 0, turnMiss: T.turnMiss, turnTotal: T.turns + T.turnMiss,
    collisionRate: T.n ? T.collisions / T.n : 0, laneErr: T.laneN ? T.lane / T.laneN : null,
  };
}

export class PPOWatch {
  constructor(model, level) {
    this.model = model; this.level = level; this.env = new DrivingEnv({ trace: true });   // trace: 센서 정답/측정 기록 (디버그 패널 전용) this.nb = new Float32Array(OBS_N);
    this.k = 0; this.acc = 0; this.tally = newTally(); this.last = null; this.history = [];
    this.decDt = this.env.dt * this.env.sub;
    this.next();
  }
  next() {
    this.seed = EVAL_BASE + (this.k % 50); this.k++;
    this.obs = this.env.reset(this.seed, this.level);
    this.act = [0, 0]; this.done = false; this.pauseT = 0;
    return this.env.world;
  }
  // 실제 경과 시간만큼 결정 진행. 에피소드가 끝나면 1.2초 멈춘 뒤 다음 시드로 (반환값 true = 월드 교체됨)
  step(realDt, timeScale) {
    if (this.done) { this.pauseT += realDt; if (this.pauseT > 1.2) { this.next(); return true; } return false; }
    this.acc = Math.min(this.acc + Math.min(realDt, 0.1) * timeScale, 0.6);
    while (this.acc >= this.decDt && !this.done) {
      this.acc -= this.decDt;
      const a = this.model.pi.forward(this.model.norm.apply(this.obs, this.nb));
      this.act = [a[0], a[1]];
      const r = this.env.step(this.act);
      this.obs = r.obs;
      if (r.done || r.truncated) {
        const m = this.env.summary();
        this.last = { seed: this.seed, reason: r.info.reason || null, ...m };
        addRun(this.tally, this.last); this.history.unshift(this.last); this.history.length = Math.min(this.history.length, 8);
        this.done = true;
      }
    }
    return false;
  }
  get world() { return this.env.world; }
  // 센서 디버그: 측정(AI가 받는 값)과 정답(디버그 전용)을 함께 반환. 정답은 정책에 전달되지 않는다
  debug() {
    const e = this.env, tr = e.obsB.lastTrace;
    if (!tr) return null;
    const net = e.world.network, conn = net.isConnector(e.ego.route.path);
    return { beams: tr.beams, angles: e.sensors.lidarAngles, refl: tr.refl, gtLaneErr: conn ? null : laneErrorNearest(e.world, e.ego), steer: e.ego.steerAngle, steerCmd: this.act[0] };
  }
  // 관측 프레임 최신 45차원 (UI 시각화용: AI가 실제로 받는 값)
  frame() { return this.obs.subarray(0, 45); }
}

export class PPOEvaluator {
  constructor(model, levels, n = 50) { this.model = model; this.levels = levels; this.n = n; this.res = {}; this.cur = null; this.cancel = false; this.running = false; }
  async run(onProgress) {
    this.running = true;
    const env = new DrivingEnv(), nb = new Float32Array(OBS_N), { pi, norm } = this.model;
    for (const lv of this.levels) {
      const T = newTally(); this.res[lv] = tallySummary(T);
      for (let s = 0; s < this.n && !this.cancel; s++) {
        let o = env.reset(EVAL_BASE + s, lv), r;
        this.cur = { level: lv, seed: s + 1 };
        let t0 = performance.now();
        do {
          r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs;
          if (performance.now() - t0 > 12) { await new Promise((res) => setTimeout(res, 0)); t0 = performance.now(); if (this.cancel) break; }
        } while (!r.done && !r.truncated);
        if (this.cancel) break;
        addRun(T, { reason: r.info.reason || null, ...env.summary() });
        this.res[lv] = tallySummary(T);
        if (onProgress) onProgress(this);
      }
    }
    this.running = false; this.cur = null;
    if (onProgress) onProgress(this);
    return this.res;
  }
}
export { LEVELS, OBS_SEG };
