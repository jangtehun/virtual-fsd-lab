// ============================================================================
//  자가진화 엔진: OpenAI-ES (진화 전략) + 결과 중심 보상
//
//  - 정책 = EvoBrain (순수 센서 입력 → MLP → [조향, 가속, 제동]). 운전 규칙 코드 없음.
//  - 세대마다 평균 가중치 θ 주변에 가우시안 변이 N개(대칭 쌍 θ ± σε)를 만들고,
//    모든 개체를 '완전히 같은' 시나리오 시드 S개(맵 위치·신호·NPC·돌발 상황·센서 노이즈 동일)에서 주행시킨다.
//  - 적합도 순위(centered rank) 가중합으로 θ를 갱신 (Adam). 역대 최고 개체(챔피언)는 고정 검증 시드로 따로 평가해 보관.
//
//  보상은 시뮬레이터 정답값(경로 진행, 차선 오차, 신호 상태)으로 계산하지만 이는 '채점'일 뿐,
//  AI 입력에는 절대 들어가지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';
import { World } from '../world/world.js';
import { SensorSuite } from '../sensors/sensorSuite.js';
import { Navigator } from '../agents/navigator.js';
import { expertAction, nextSignal } from '../agents/expert.js';
import { rng, wrapAngle } from '../util/math.js';
import { EvoBrain, EVO_IN, buildEvoInput, paramCount, f32ToB64, b64ToF32 } from './evoBrain.js';

// 시드 고정 가우시안 난수 (변이 노이즈 재현용)
export function makeGauss(seed) {
  let s = seed >>> 0, spare = null;
  const u = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; };
  return () => {
    if (spare !== null) { const v = spare; spare = null; return v; }
    const r = Math.sqrt(-2 * Math.log(u())), th = 2 * Math.PI * u();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

export const DEATH_LABEL = { collision: '충돌', offroad: '도로 이탈', redlight: '신호 위반', wrongway: '역주행·중앙선', stall: '정체', timeout: '시간 종료' };

// ------------------------------------------------------------ 한 에피소드 ----
// 결정론: 같은 시드 → 같은 월드(맵 위치·신호 위상·NPC·보행자·돌발 상황)와 같은 센서 노이즈 열
export class EvoEpisode {
  constructor(params, seed, view, opts = {}) {
    const E = CONFIG.evo;
    this.seed = seed; this.view = view;
    this.maxTime = opts.seconds ?? E.episodeSeconds;
    this.brain = new EvoBrain(params);
    rng.setState(seed ^ 0x9e3779b9);                 // 센서 노이즈 열 고정
    this.world = new World(seed);
    this.world.npcController = null;                  // NPC = 전문가 운전 (모든 개체에 동일한 교통 환경)
    this.ego = this.world.ego;
    this.sensors = new SensorSuite(); this.sensors.reset();
    this.nav = new Navigator(); this.nav.reset(); this.nav.newTrip(this.world, this.ego);
    this.x = new Float32Array(EVO_IN);
    this.img = null;
    this.ctrl = { steer: 0, throttle: 0, brake: 0 };
    this.sensorEvery = Math.max(1, Math.round(CONFIG.sim.physicsHz / CONFIG.sensors.sensorHz));
    this.tick = 0;
    this.score = 0; this.dist = 0; this.redWait = 0; this.stallT = 0; this.wrongT = 0;
    this.parts = { progress: 0, lane: 0, red: 0, death: 0 };
    this.done = false; this.death = null;
  }

  // 물리 스텝 n번 진행. 끝나면 true
  run(n) {
    for (let i = 0; i < n && !this.done; i++) this._step();
    return this.done;
  }

  _end(reason) {
    this.done = true; this.death = reason;
    if (reason !== 'timeout') { this.score += CONFIG.evo.deathPenalty; this.parts.death += CONFIG.evo.deathPenalty; }
  }

  _step() {
    const E = CONFIG.evo, w = this.world, ego = this.ego, dt = CONFIG.sim.dt, net = w.network;
    const sensorTick = this.tick % this.sensorEvery === 0;
    this.tick++;
    if (sensorTick) {
      // 센서 읽기: 광각 카메라만 렌더(망원 생략), LiDAR/Radar/IMU — AI 입력은 이것뿐
      this.view.sync(w);
      const obs = this.sensors.read(w, ego, this.nav, this.view, dt * this.sensorEvery, this.img, true, { wideOnly: true });
      this.img = obs.image; this.obs = obs;
      this.nav.plan(w, ego, obs, 0);                  // 내비: 회전 차선 준비 (경로 안내 — 운전 규칙 아님)
      buildEvoInput(obs, this.nav.turnCmd, this.x);
      this.ctrl = this.brain.act(this.x);
      // ---- 보상: 차선 중앙 유지 보너스 (주행 중일 때만) ----
      if (ego.v > 1.0) {
        const le = ego.d - ego.refOffset;
        const b = E.laneBonus * Math.exp(-((le / 0.8) ** 2));
        this.score += b; this.parts.lane += b;
      }
      // ---- 보상: 적색 신호 정지선 앞 정상 정지 ----
      const sig = nextSignal(w, ego);
      const atRed = !!(sig && sig.state === 'red' && sig.stopDist > -0.5 && sig.stopDist < E.redStopZone);
      if (atRed && ego.v < 0.5 && this.redWait < E.redWaitMaxTicks) { this.redWait++; this.score += E.redWaitReward; this.parts.red += E.redWaitReward; }
      // ---- 정체 판정: 정지했는데 전문가라면 출발했을 상황 (적색 신호 대기·앞차 대기·보행자 양보는 제외) ----
      if (ego.v < 0.5) {
        const a = expertAction(w, ego);
        this.stallT = a.throttle > 0.15 ? this.stallT + dt * this.sensorEvery : 0;
        if (this.stallT > E.stallSeconds) { this._end('stall'); return; }
      } else this.stallT = 0;
    }
    ego.controls = this.ctrl;
    ego.driver = 'evo';
    w.step(dt);
    // ---- 보상: 경로 방향 전진 거리 ----
    const path = net.path(ego.route.path);
    const pt = path.pointAt(ego.s);
    const tangent = ego.route.dir < 0 ? pt.heading + Math.PI : pt.heading;
    const err = wrapAngle(ego.h - tangent);
    const prog = ego.v * dt * Math.cos(err);
    this.score += E.progressReward * prog; this.parts.progress += E.progressReward * prog;
    this.dist += Math.max(0, prog);
    this.wrongT = Math.abs(err) > (100 * Math.PI) / 180 && ego.v > 0.5 ? this.wrongT + dt : 0;
    // ---- 즉사 이벤트 ----
    for (const e of w.events) {
      if (e.car !== ego) continue;
      if (e.type === 'collision') { this._end(e.kind === 'offroad' || e.kind === 'missedturn' ? 'offroad' : 'collision'); return; }
      if (e.type === 'centerline') { this._end('wrongway'); return; }
      if (e.type === 'redlight') { this._end('redlight'); return; }
      if (e.type === 'turnAbort') this.nav.newTrip(w, ego);
    }
    if (this.wrongT > 0.5) { this._end('wrongway'); return; }
    if (this.nav.update(w, ego)) this.nav.newTrip(w, ego);
    if (w.time >= this.maxTime) this._end('timeout');
  }

  result() {
    return { seed: this.seed, score: this.score, dist: this.dist, time: this.world.time, death: this.death, redWait: this.redWait, parts: this.parts };
  }
}

// --------------------------------------------------------------- ES 엔진 ----
export class EvoTrainer {
  constructor(view) {
    this.view = view;
    this.running = false;
    this.paused = false;
    this.onUpdate = null;          // UI 갱신 콜백
    this.onSave = null;            // 자동 저장 콜백 (state) => Promise
    this.reset();
  }

  reset() {
    const E = CONFIG.evo;
    this.n = paramCount();
    this.theta = EvoBrain.randomParams(makeGauss(E.initSeed));
    this.m = new Float32Array(this.n); this.v = new Float32Array(this.n); this.t = 0;
    this.gen = 0;
    this.history = [];             // { gen, best, mean, valMean, valBest, champ, sec, dist, deaths }
    this.champion = null;          // { params, score(검증), gen, from }
    this.progress = null;          // 현재 세대 진행 { gen, done, total }
    this.lastGen = null;
    this.totalEpisodes = 0; this.totalSimSec = 0; this.totalWallSec = 0;
  }

  get championParams() { return this.champion ? this.champion.params : this.theta; }

  trainSeeds(gen) { const E = CONFIG.evo; return Array.from({ length: E.scenarios }, (_, k) => E.seedBase + gen * 7919 + k * 104729); }

  // 여러 시드 연속 평가 (프레임을 양보하며 실행). 반환: 시드별 결과
  async evalParams(params, seeds) {
    const out = [];
    for (const sd of seeds) {
      const ep = new EvoEpisode(params, sd, this.view);
      while (!ep.done) {
        while (this.paused && this.running) await sleep(100);
        if (!this.running) throw new StopSignal();
        const t0 = performance.now();
        while (!ep.done && performance.now() - t0 < CONFIG.evo.sliceMs) ep.run(4);
        await yieldFrame();
      }
      const r = ep.result();
      this.totalEpisodes++; this.totalSimSec += r.time;
      out.push(r);
    }
    return out;
  }

  async start() {
    if (this.running) { this.paused = false; return; }
    this.running = true; this.paused = false;
    const saved = rng.getState();
    try {
      while (this.running) await this._generation();
    } catch (e) {
      if (!(e instanceof StopSignal)) throw e;
    } finally {
      rng.setState(saved);
      this.running = false; this.progress = null;
      this.onUpdate && this.onUpdate();
    }
  }
  pause() { this.paused = true; this.onUpdate && this.onUpdate(); }
  resume() { this.paused = false; this.onUpdate && this.onUpdate(); }
  stop() { this.running = false; }

  async _generation() {
    const E = CONFIG.evo, n = this.n, N = E.population, half = N >> 1, sigma = E.sigma;
    const g = this.gen, seeds = this.trainSeeds(g);
    const tWall = performance.now();
    const gauss = makeGauss(E.noiseSeed + g * 1000003);
    // 대칭 변이 쌍: ε_k, 개체 2k = θ + σε_k, 2k+1 = θ − σε_k
    const eps = Array.from({ length: half }, () => { const e = new Float32Array(n); for (let i = 0; i < n; i++) e[i] = gauss(); return e; });
    const fit = new Float64Array(N), res = [];
    const cand = new Float32Array(n);
    this.progress = { gen: g, done: 0, total: N + 2, phase: '변이 개체 평가' };
    for (let k = 0; k < N; k++) {
      const e = eps[k >> 1], sgn = k & 1 ? -1 : 1;
      for (let i = 0; i < n; i++) cand[i] = this.theta[i] + sgn * sigma * e[i];
      const r = await this.evalParams(cand, seeds);
      fit[k] = r.reduce((s, x) => s + x.score, 0);
      res.push(r);
      this.progress.done = k + 1;
      this.onUpdate && this.onUpdate();
    }
    // 세대 최고 개체 (재구성용 인덱스)
    let bi = 0; for (let k = 1; k < N; k++) if (fit[k] > fit[bi]) bi = k;
    const bestParams = new Float32Array(n);
    { const e = eps[bi >> 1], sgn = bi & 1 ? -1 : 1; for (let i = 0; i < n; i++) bestParams[i] = this.theta[i] + sgn * sigma * e[i]; }

    // 순위 기반 적합도 정형화 (centered rank, -0.5 ~ +0.5): 점수 크기·이상치에 둔감
    const order = Array.from({ length: N }, (_, k) => k).sort((a, b) => fit[a] - fit[b]);
    const util = new Float64Array(N);
    order.forEach((k, r) => { util[k] = r / (N - 1) - 0.5; });
    // 기울기 추정 ĝ = 1/(Nσ) Σ u_k·(±ε) → Adam 상승 + L2 감쇠
    const grad = new Float32Array(n);
    for (let p = 0; p < half; p++) {
      const c = (util[2 * p] - util[2 * p + 1]) / (N * sigma), e = eps[p];
      for (let i = 0; i < n; i++) grad[i] += c * e[i];
    }
    this.t++;
    const b1 = 0.9, b2 = 0.999, lr = E.learningRate, l2 = E.l2;
    const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    for (let i = 0; i < n; i++) {
      const gi = grad[i] - l2 * this.theta[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * gi;
      this.v[i] = b2 * this.v[i] + (1 - b2) * gi * gi;
      this.theta[i] += (lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + 1e-8);
    }

    // 챔피언 후보 검증: 세대 최고 개체 & 갱신된 평균 θ를 '고정' 검증 시드에서 평가 (세대 간 공정 비교)
    this.progress.phase = '챔피언 검증';
    const vBest = await this.evalParams(bestParams, E.valSeeds);
    this.progress.done = N + 1;
    const thetaCopy = this.theta.slice();
    const vMean = await this.evalParams(thetaCopy, E.valSeeds);
    this.progress.done = N + 2;
    const sum = (r) => r.reduce((s, x) => s + x.score, 0);
    const sB = sum(vBest), sM = sum(vMean);
    let newChamp = false;
    const consider = (score, params, from, runs) => {
      if (!this.champion || score > this.champion.score) { this.champion = { params, score, gen: g, from, runs }; newChamp = true; }
    };
    consider(sB, bestParams, '세대 최고 개체', vBest);
    consider(sM, thetaCopy, '평균 가중치', vMean);

    const all = res.flat();
    const deaths = {};
    for (const r of all) deaths[r.death] = (deaths[r.death] || 0) + 1;
    const sec = (performance.now() - tWall) / 1000;
    this.totalWallSec += sec;
    const mean = fit.reduce((a, b) => a + b, 0) / N;
    const rec = {
      gen: g, best: fit[bi], mean, valBest: sB, valMean: sM, champ: this.champion.score, newChamp,
      sec: +sec.toFixed(1), simSec: +all.reduce((s, r) => s + r.time, 0).toFixed(1),
      dist: +(all.reduce((s, r) => s + r.dist, 0) / all.length).toFixed(1), deaths, seeds,
      valDist: +(vMean.reduce((s, r) => s + r.dist, 0) / vMean.length).toFixed(1),
    };
    this.history.push(rec);
    this.lastGen = rec;
    this.gen++;
    this.progress = null;
    this.onUpdate && this.onUpdate();
    if (this.onSave && (this.gen % CONFIG.evo.autosaveEvery === 0 || newChamp)) { try { await this.onSave(this.serialize()); } catch { /* 저장 실패는 학습을 막지 않음 */ } }
  }

  // ------------------------------------------------------------ 저장 ----
  serialize() {
    return {
      gen: this.gen, t: this.t, theta: f32ToB64(this.theta), m: f32ToB64(this.m), v: f32ToB64(this.v),
      history: this.history, totals: { ep: this.totalEpisodes, sim: this.totalSimSec, wall: this.totalWallSec },
      champion: this.champion ? { ...this.champion, params: f32ToB64(this.champion.params) } : null,
    };
  }
  deserialize(s) {
    const th = b64ToF32(s.theta);
    if (th.length !== this.n) throw new Error('저장된 진화 상태의 신경망 구조가 다릅니다');
    this.theta = th; this.m = b64ToF32(s.m); this.v = b64ToF32(s.v); this.t = s.t; this.gen = s.gen;
    this.history = s.history || [];
    this.lastGen = this.history[this.history.length - 1] || null;
    this.champion = s.champion ? { ...s.champion, params: b64ToF32(s.champion.params) } : null;
    const T = s.totals || {}; this.totalEpisodes = T.ep || 0; this.totalSimSec = T.sim || 0; this.totalWallSec = T.wall || 0;
  }
  // 외부 챔피언 불러오기: 챔피언 + 진화 평균의 출발점으로 사용
  adoptChampion(params, meta = {}) {
    this.champion = { params, score: meta.score ?? -Infinity, gen: meta.gen ?? this.gen, from: '불러온 파일' };
    this.theta = params.slice(); this.m.fill(0); this.v.fill(0); this.t = 0;
  }
}

class StopSignal extends Error {}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// 다음 이벤트 루프 턴으로 양보 (setTimeout 4ms 최소 지연 없이): 화면·입력이 멈추지 않게
let ch = null, queue = [];
function yieldFrame() {
  if (typeof MessageChannel === 'undefined') return new Promise((r) => setTimeout(r, 0));
  if (!ch) { ch = new MessageChannel(); ch.port1.onmessage = () => { const q = queue; queue = []; q.forEach((f) => f()); }; }
  return new Promise((r) => { queue.push(r); ch.port2.postMessage(0); });
}
