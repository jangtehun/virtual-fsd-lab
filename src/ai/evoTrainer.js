// ============================================================================
//  자가진화 엔진 v2: OpenAI-ES + 4단계 커리큘럼 (scenarios.js) + 가중치 계승
//
//  - 세대당 대칭 변이 쌍 N/2개 (θ + σε, θ − σε), 활성 파라미터만 변이·갱신 (단계별 입력 묶음)
//  - 세대의 모든 개체가 '같은' 학습 시나리오 4개(코스·출발 자세·마찰·교통·센서 노이즈 동일)에서 주행, 점수 합산
//  - 순위 정형화(centered rank) + Adam. 기본 주행·계승 모델은 평균 가중치 θ, 챔피언은 별도 보관
//  - 매 세대 평균 θ와 세대 최고 개체를 고정 검증 시드 8개로 평가 → 챔피언 선정·졸업 판정
//    졸업 후보는 학습·검증에 한 번도 쓰지 않은 시험 시드 8개로 재확인한 뒤에만 졸업
//  채점은 시뮬레이터 정답값(차선 오차·경로·신호 상태)으로 하지만 AI 입력에는 절대 들어가지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';
import { SensorSuite, LIDAR_N, IMG_W, IMG_H, TELE_W } from '../sensors/sensorSuite.js';
import { Navigator } from '../agents/navigator.js';
import { expertAction, nextSignal } from '../agents/expert.js';
import { rng, wrapAngle } from '../util/math.js';
import { EvoBrain, EVO_IN, EVO_RANGING_N, EVO_LAYERS, SEG, TELE_WIN, migrateV2, V2_LAYERS, buildEvoInput, paramCount, trainableIndices, f32ToB64, b64ToF32 } from './evoBrain.js';
import { STAGES, MAX_STAGE, makeStageWorld, laneErrorNearest, laneIndexNearest } from './scenarios.js';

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

export const DEATH_LABEL = { collision: '충돌', offroad: '도로 이탈', departure: '차선 이탈', redlight: '신호 위반', wrongway: '역주행·중앙선', stall: '정체·저속', turn: '회전 명령 위반', timeout: '시간 종료' };

function corr(a, b) {
  const n = a.length; if (n < 10) return null;
  let ma = 0, mb = 0; for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n;
  let ab = 0, aa = 0, bb = 0; for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
  return aa > 1e-12 && bb > 1e-12 ? ab / Math.sqrt(aa * bb) : null;
}

// ------------------------------------------------------------ 한 에피소드 ----
export class EvoEpisode {
  constructor(params, seed, stage, view = null, opts = {}) {
    const S = (this.S = STAGES[stage]);
    this.stage = stage; this.seed = seed; this.view = view;
    if (S.camera && !view) throw new Error(`${S.name}는 카메라 렌더(SceneView)가 필요합니다`);
    this.maxTime = opts.seconds ?? S.episodeSeconds;
    this.brain = new EvoBrain(params, S.inputs);
    rng.setState((seed ^ 0x9e3779b9) >>> 0);                    // 센서 노이즈 열 고정
    const { world, ego } = makeStageWorld(stage, seed, { harsh: opts.spawnHarsh, train: !!opts.train });
    // 채점 엄격도 커리큘럼 (학습 시나리오 전용, 검증·졸업 시험은 항상 1 = 단계 기준 그대로)
    //  level 0: 이탈 1.3m·1.0초, 중앙 계수 σ 0.8 → level 1: 단계 기준 (1단계 0.75m·0.3초, σ 0.35)
    //  relaxedGrade에 있는 항목(이탈 거리·시간, 중앙 계수, 정지선 허용, 녹색 출발 시간)을 엄격도에 따라 선형 보간
    const lv = opts.strict ?? 1, G0 = S.grade, R = S.relaxedGrade;
    this.G = { ...G0 };
    if (lv < 1 && R) for (const k of Object.keys(R)) this.G[k] = R[k] + (G0[k] - R[k]) * Math.max(0, lv);
    this.world = world; this.ego = ego;
    this.sensors = new SensorSuite(); this.sensors.reset();
    if (S.lidarNoise !== undefined) this.sensors.lidarNoise = S.lidarNoise;
    this.nav = null;
    if (S.world === 'city') { this.nav = new Navigator(); this.nav.reset(); this.nav.newTrip(world, ego); }
    this.x = new Float32Array(EVO_IN);
    this.img = null; this.prevR = null;
    this.ranging = new Float32Array(EVO_RANGING_N);
    this.ctrl = { steer: 0, throttle: 0, brake: 0 }; this.prevSteer = null;
    this.sensorEvery = Math.max(1, Math.round(CONFIG.sim.physicsHz / CONFIG.sensors.sensorHz));
    this.tick = 0;
    this.score = 0; this.dist = 0; this.redWait = 0;
    this.departT = 0; this.slowT = 0; this.wrongT = 0;
    this.parts = { progress: 0, jerk: 0, red: 0, death: 0 };
    this.st = { laneAbs: 0, laneN: 0, laneMax: 0, es: [], steers: [], ffres: [], recovered: null, turnsOk: 0, redApproach: 0, stops: [], reactions: [] };
    this.sig = { prevStop: undefined, prevId: -1, stoppedAt: null, waitRed: null, greenT: null, reacted: false };
    // 시각 도메인 무작위화 (시드별 밝기·대비, 프레임별 픽셀 노이즈) — 렌더된 RGB에 적용
    this.visual = world.visual || null;
    if (this.visual) this.vg = makeGauss(this.visual.seed);
    this.done = false; this.death = null;
    this.trace = opts.trace || null;
  }

  run(n) { for (let i = 0; i < n && !this.done; i++) this._step(); return this.done; }

  // RGB(uint8) 밝기·대비 변환 + 가우시안 픽셀 노이즈 (광각 + 망원 크롭 영역)
  _applyVisual(img, wideOnly) {
    // 광각 전체 + (망원 사용 시) 크롭 창만 변환: 크롭 밖 망원 픽셀은 렌더되지 않아 매 프레임 누적 변환되는 것을 방지
    const V = this.visual, g = this.vg, ns = V.noise * 255;
    const px = (i) => { const v = ((img[i] - 128) * V.c + 128) * V.b + g() * ns; img[i] = v < 0 ? 0 : v > 255 ? 255 : v; };
    const W3 = IMG_W * IMG_H * 3;
    for (let i = 0; i < W3; i++) px(i);
    if (wideOnly) return;
    const T = TELE_WIN;
    for (let y = 0; y < T.h; y++) for (let x = 0; x < T.w; x++) { const p = W3 + ((T.r0 + y) * TELE_W + T.c0 + x) * 3; px(p); px(p + 1); px(p + 2); }
  }

  // 2단계 신호 채점 (매 물리 스텝): 적색 중 앞범퍼가 정지선을 redLineTol 넘으면 즉사, 정밀 정차 보상, 녹색 출발 타이머
  _signals(sensorTick) {
    const G = this.G, w = this.world, ego = this.ego, Sg = this.sig;
    const sig = nextSignal(w, ego);
    const id = sig ? sig.inter.id : -1;
    if (sig && sig.state === 'red' && Sg.prevId === id && Sg.prevStop !== undefined && Sg.prevStop > -G.redLineTol && sig.stopDist <= -G.redLineTol) { this._end('redlight'); return false; }
    Sg.prevStop = sig ? sig.stopDist : undefined; Sg.prevId = id;
    if (!sig) return true;
    const stopped = ego.v < 0.3;
    if (sig.state === 'red' && sig.stopDist > 0 && sig.stopDist < 30) this.st.redApproach += sensorTick ? 1 : 0;
    // 정차 기록 (적색 앞 첫 정차 거리) + 보상: 정지선 전방 0.5~3.5m에 섰을 때만 (4.5m 이상 앞 정차는 보상 없음)
    if (sig.state === 'red' && stopped && sig.stopDist > -G.redLineTol && sig.stopDist < 15) {
      if (Sg.stoppedAt !== id) { Sg.stoppedAt = id; this.st.stops.push(Math.max(0, sig.stopDist)); }
      Sg.waitRed = id;
      if (sensorTick && sig.stopDist >= G.stopZone[0] && sig.stopDist <= G.stopZone[1] && this.redWait < G.redWaitMaxTicks) { this.redWait++; this.score += G.redWaitReward; this.parts.red += G.redWaitReward; }
    }
    // 녹색 출발: 적색 대기 중 녹색으로 바뀐 뒤 greenStartSec 안에 3m/s에 못 미치면 정체 즉사 (앞을 막는 보행자 등 전문가도 못 가는 상황은 타이머 연장)
    if (Sg.waitRed === id && sig.state === 'green' && Sg.greenT === null) { Sg.greenT = w.time; Sg.reacted = false; }
    if (Sg.greenT !== null) {
      if (sensorTick && expertAction(w, ego).throttle < 0.15) Sg.greenT = w.time;   // 출발하면 안 되는 상황 (보행자·장애물)
      const dtG = w.time - Sg.greenT;
      if (!Sg.reacted && ego.v >= 1.0) { Sg.reacted = true; this.st.reactions.push(dtG); }
      if (ego.v >= G.greenStartSpeed) { Sg.greenT = null; Sg.waitRed = null; Sg.stoppedAt = null; }
      else if (dtG > G.greenStartSec) { this._end('stall'); return false; }
    }
    return true;
  }

  _end(reason) {
    this.done = true; this.death = reason;
    if (reason === 'timeout') return;
    const pen = reason === 'turn' ? this.G.turnPenalty : reason === 'redlight' && this.G.redPenalty ? this.G.redPenalty : this.G.deathPenalty;
    this.score += pen; this.parts.death += pen;
  }

  _sense() {
    const S = this.S, w = this.world, ego = this.ego, dtS = CONFIG.sim.dt * this.sensorEvery;
    let image = null, speed;
    if (S.world === 'track') {
      // 1단계: 카메라 렌더 없음 → LiDAR·Radar·휠 속도만 직접 측정 (센서 노이즈 포함)
      const lid = this.sensors.lidar(w, ego), rad = this.sensors.radar(w, ego, dtS);
      for (let i = 0; i < LIDAR_N; i++) this.ranging[i] = lid.ranges[i] / CONFIG.sensors.lidar.maxRange;
      this.ranging.set(rad.feat, LIDAR_N);
      speed = Math.max(0, ego.v + rng.gauss() * 0.05);
    } else {
      this.view.sync(w);
      const tele = S.inputs.includes('tele');
      const obs = this.sensors.read(w, ego, this.nav, this.view, dtS, this.img, true, tele ? { teleCrop: [TELE_WIN.r0, TELE_WIN.c0, TELE_WIN.h, TELE_WIN.w] } : { wideOnly: true });
      this.img = image = obs.image;
      if (this.visual) this._applyVisual(image, !S.inputs.includes('tele'));
      this.ranging.set(obs.vec.subarray(0, EVO_RANGING_N));
      speed = obs.imu.speed;
      this.nav.plan(w, ego, obs, 0);
    }
    buildEvoInput({ ranging: this.ranging, prevRanging: this.prevR, speed, navTurn: this.nav ? this.nav.turnCmd : 0, image }, S.inputs, this.x);
    this.prevR = this.prevR || new Float32Array(EVO_RANGING_N);
    this.prevR.set(this.ranging);
  }

  _step() {
    const S = this.S, G = this.G, w = this.world, ego = this.ego, dt = CONFIG.sim.dt, net = w.network;
    const sensorTick = this.tick % this.sensorEvery === 0;
    this.tick++;
    if (sensorTick) {
      this._sense();
      this.ctrl = this.brain.act(this.x);
      // 조향 떨림 페널티
      if (this.prevSteer !== null) { const j = -G.steerJerk * Math.abs(this.ctrl.steer - this.prevSteer); this.score += j; this.parts.jerk += j; }
      this.prevSteer = this.ctrl.steer;
      // 지표 기록 (조향 vs 차선 오차, 곡률 피드포워드 제거 성분)
      const onConn = net.isConnector(ego.route.path);
      if (!onConn && ego.v > 1) {
        const e = laneErrorNearest(w, ego);
        const kap = net.paths[ego.route.path].curvatureAt(ego.s) * ego.route.dir;
        const ff = Math.atan(CONFIG.vehicle.wheelBase * kap) / CONFIG.vehicle.maxSteerAngle;
        this.st.es.push(e); this.st.steers.push(this.ctrl.steer); this.st.ffres.push(this.ctrl.steer - ff);
        if (this.trace) this.trace.push({ t: w.time, e, steer: this.ctrl.steer, v: ego.v, kap });
      }
      // 신호 대기 보상 (2단계 이상: 적색 신호 정지선 앞 정지)
      if (S.world === 'city' && !G.redRule) {
        const sig = nextSignal(w, ego);
        const atRed = !!(sig && sig.state === 'red' && sig.stopDist > -0.5 && sig.stopDist < G.redStopZone);
        if (sig && sig.state === 'red' && sig.stopDist < 30 && sig.stopDist > 0) this.st.redApproach++;
        if (atRed && ego.v < 0.5 && this.redWait < G.redWaitMaxTicks) { this.redWait++; this.score += G.redWaitReward; this.parts.red += G.redWaitReward; }
      }
    }
    ego.controls = this.ctrl;
    ego.driver = 'evo';
    w.step(dt);
    // ---- 전진 보상 × 차선 중앙 계수 (과속 상한) ----
    const path = net.path(ego.route.path);
    const pt = path.pointAt(ego.s);
    const tangent = ego.route.dir < 0 ? pt.heading + Math.PI : pt.heading;
    const err = wrapAngle(ego.h - tangent);
    const e = laneErrorNearest(w, ego), ae = Math.abs(e);
    const fwd = Math.min(ego.v, G.vCap) * dt * Math.cos(err);
    const prog = G.progress * fwd * Math.exp(-((e / G.laneSigma) ** 2));
    this.score += prog; this.parts.progress += prog;
    this.dist += Math.max(0, ego.v * dt * Math.cos(err));
    if (ego.v > 1 && !net.isConnector(ego.route.path)) { this.st.laneAbs += ae; this.st.laneN++; this.st.laneMax = Math.max(this.st.laneMax, ae); }
    if (this.st.recovered === null && ae < 0.15) this.st.recovered = w.time;
    if (G.redRule && !this._signals(sensorTick)) return;
    // ---- 즉사 판정 ----
    for (const ev of w.events) {
      if (ev.car !== ego) continue;
      if (ev.type === 'collision') { this._end(ev.kind === 'offroad' || ev.kind === 'missedturn' ? 'offroad' : 'collision'); return; }
      if (ev.type === 'centerline') { this._end('wrongway'); return; }
      if (ev.type === 'redlight' && !G.redRule) { this._end('redlight'); return; }
      if (ev.type === 'turnDone') this.st.turnsOk++;
      if (ev.type === 'turnAbort') {
        // 내비의 회전 차선 변경 요청이 월드에서 아직 실행 대기 중(lcPending: 적색 정지·보행자 양보 중 요청)이면 운전자가 회전할 방법이 없음
        //  → 위반으로 보지 않고 경로만 다시 잡음 (BC 엔진과 같은 처리). 그 외 회전 포기는 회전 명령 위반으로 즉사
        if (ego.lcPending) { this.st.turnExcused = (this.st.turnExcused || 0) + 1; if (this.nav) this.nav.newTrip(w, ego); continue; }
        this._end('turn'); return;
      }
    }
    // 이탈 시간: 차선 중심에서 departM 넘게 벗어난 '주행' 시간 (정차 중 < 1m/s에는 쌓지 않음: 차선 변경 중 적색 정차 등)
    if (!(ae > G.departM) || net.isConnector(ego.route.path)) this.departT = 0;
    else if (ego.v >= 1.0 || !this.nav) this.departT += dt;
    // 우회 추월 예외 (2단계 이상): 같은 방향 전방 35m 안에 정지 장애물(고장·사고 차량)이 있거나 옆을 지나는 중이면
    //  인접 차선 점유를 6초까지 허용. 구간을 지나 원래 차선으로 돌아오지 않거나 연석을 넘으면 기존대로 처리
    let allow = G.departSec;
    if (G.overtakeSec && this.departT > G.departSec && this._blockedNear()) allow = G.overtakeSec;
    // 내비가 회전 차선으로 차선 변경을 지시한 상태(목표 차선 ≠ 현재 가장 가까운 차선)면 차선을 건너는 동안 navLaneChangeSec까지 허용
    //  차선 변경 진행 표시: 목표 차선이 바뀐 순간부터 새 차선 중심 30cm 안에 들어올 때까지 (정차로 걸쳐 멈춘 경우 포함)
    if (this._lane !== undefined && ego.route.lane !== this._lane) this.lcActive = true;
    this._lane = ego.route.lane;
    if (this.lcActive && ae < 0.3 && ego.route.lane === laneIndexNearest(w, ego)) this.lcActive = false;
    if (G.navLaneChangeSec && this.nav && this.departT > G.departSec && (this.lcActive || ego.lcDir !== 0)) allow = Math.max(allow, G.navLaneChangeSec);
    if (this.departT > allow) { this._end('departure'); return; }
    this.wrongT = Math.abs(err) > (100 * Math.PI) / 180 && ego.v > 0.5 ? this.wrongT + dt : 0;
    if (this.wrongT > 0.5) { this._end('wrongway'); return; }
    // 저속·정체: 1단계는 무조건(속도 < 5m/s 1.5초), 2단계 이상은 BC 벤치마크와 같은 기준 — 정지(< 0.5m/s)했는데 전문가라면 가속했을 상황이 3초
    if (ego.v < G.minSpeed) {
      let counts = true;
      if (G.stallNeedsGo && sensorTick) this._wantsGo = expertAction(w, ego).throttle > 0.15;
      if (G.stallNeedsGo) counts = !!this._wantsGo;
      this.slowT = counts ? this.slowT + dt : 0;
      if (this.slowT > G.minSpeedSec) { this._end('stall'); return; }
    } else this.slowT = 0;
    if (this.nav && this.nav.update(w, ego)) this.nav.newTrip(w, ego);
    if (w.time >= this.maxTime) this._end('timeout');
  }

  _blockedNear() {
    const w = this.world, ego = this.ego, path = w.network.paths[ego.route.path];
    if (!path || w.network.isConnector(ego.route.path)) return false;
    for (const c of w.cars) {
      if (c === ego || !c.alive || !(c.broken || c.v < 0.3) || c.route.path !== ego.route.path || c.route.dir !== ego.route.dir) continue;
      const a = path.ds(ego.s, c.s, ego.route.dir);
      if (a > -8 && a < this.G.overtakeLook) return true;
    }
    return false;
  }

  // 에피소드가 끝난 뒤 큰 참조 해제 (월드·센서·카메라 버퍼·추적 배열)
  dispose() {
    this.world = null; this.ego = null; this.sensors = null; this.nav = null; this.img = null; this.x = null; this.prevR = null; this.ranging = null;
    this.brain = null; this.trace = null; this.vg = null;
    if (this.st) { this.st.es = null; this.st.steers = null; this.st.ffres = null; }
  }

  result() {
    const st = this.st;
    return {
      seed: this.seed, stage: this.stage, score: this.score, dist: this.dist, time: this.world.time, death: this.death, parts: this.parts,
      laneErr: st.laneN ? st.laneAbs / st.laneN : null, laneMax: st.laneMax, departure: this.death === 'departure' ? 1 : 0,
      corr: corr(st.steers, st.es), corrFF: corr(st.ffres, st.es),
      recovery: st.recovered, turnsOk: st.turnsOk, redWait: this.redWait, redApproach: st.redApproach,
      minRadius: this.world.network.isTrack ? this.world.network.paths[0].minRadius : null,
      stops: st.stops, reactions: st.reactions, scn: this.world.scn ? this.world.scn.kind : null,
    };
  }
}

// 결과 묶음 요약 (검증·졸업 판정·보고용)
export function summarize(rs) {
  const n = rs.length, km = rs.reduce((s, r) => s + r.dist, 0) / 1000;
  const mean = (k) => { const v = rs.map((r) => r[k]).filter((x) => x !== null && x !== undefined); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const deaths = {}; for (const r of rs) deaths[r.death] = (deaths[r.death] || 0) + 1;
  return {
    n, score: rs.reduce((s, r) => s + r.score, 0), dist: mean('dist'), laneErrCm: mean('laneErr') === null ? null : mean('laneErr') * 100,
    laneMaxCm: Math.max(...rs.map((r) => r.laneMax)) * 100, departures: rs.reduce((s, r) => s + r.departure, 0),
    corr: mean('corr'), corrFF: mean('corrFF'), recoveryMax: Math.max(...rs.map((r) => (r.recovery === null ? 99 : r.recovery))),
    recoveryMean: mean('recovery'), deaths, km, redRuns: deaths.redlight || 0, turnsOk: rs.reduce((s, r) => s + r.turnsOk, 0), turnFails: deaths.turn || 0,
    collisions: deaths.collision || 0,
    // 2단계: 적색 정차 거리(정지선 앞, m) · 녹색 출발 반응 시간(초, 1m/s 도달) · 사고/위반 종료 수(시간 종료 제외)
    stopDistMean: (() => { const a = rs.flatMap((r) => r.stops || []); return a.length ? a.reduce((x, y) => x + y, 0) / a.length : null; })(),
    stopN: rs.reduce((x, r) => x + (r.stops ? r.stops.length : 0), 0),
    reactionMean: (() => { const a = rs.flatMap((r) => r.reactions || []); return a.length ? a.reduce((x, y) => x + y, 0) / a.length : null; })(),
    reactionN: rs.reduce((x, r) => x + (r.reactions ? r.reactions.length : 0), 0),
    failures: rs.filter((r) => r.death !== 'timeout').length,
  };
}

// 졸업 판정 (1단계: 차선 오차·이탈·주행 거리·복귀 시간. 상관 −0.7은 보고만 — 전문가도 미달하는 지표라 졸업 조건에서 제외)
export function graduationCheck(stage, sm) {
  const g = STAGES[stage].graduation;
  if (!g) return { pass: false, items: [] };
  const items = [];
  if (g.laneErrCm !== undefined) items.push({ k: `평균 차선 오차 ≤ ${g.laneErrCm}cm`, v: sm.laneErrCm, ok: sm.laneErrCm !== null && sm.laneErrCm <= g.laneErrCm });
  if (g.departures !== undefined) items.push({ k: '차선 이탈 0회', v: sm.departures, ok: sm.departures <= g.departures });
  if (g.dist !== undefined) items.push({ k: `평균 주행 ≥ ${g.dist}m`, v: sm.dist, ok: sm.dist >= g.dist });
  if (stage === 1) items.push({ k: '비스듬한 출발 후 3초 내 ±15cm 복귀 (전 시드)', v: sm.recoveryMax, ok: sm.recoveryMax <= 3 });
  if (g.redRunPerKm !== undefined) items.push({ k: '신호 위반 0', v: sm.redRuns, ok: sm.redRuns === 0 });
  if (g.turnOkRate !== undefined) { const t = sm.turnsOk + sm.turnFails; items.push({ k: `회전 성공률 ≥ ${g.turnOkRate * 100}%`, v: t ? sm.turnsOk / t : null, ok: t > 0 && sm.turnsOk / t >= g.turnOkRate }); }
  // 2단계: 처음 보는 시드 전부에서 사고·위반 없이 시간 종료 (신호 위반·차선 이탈·충돌·도로 이탈·역주행·회전 위반·정체 모두 0)
  if (g.noFailures) {
    items.push({ k: '신호 위반 0', v: sm.redRuns, ok: sm.redRuns === 0 });
    items.push({ k: '차선 이탈·충돌·도로 이탈 0', v: sm.departures + sm.collisions + (sm.deaths.offroad || 0) + (sm.deaths.wrongway || 0), ok: sm.departures + sm.collisions + (sm.deaths.offroad || 0) + (sm.deaths.wrongway || 0) === 0 });
    items.push({ k: '회전 위반·정체 0', v: sm.turnFails + (sm.deaths.stall || 0), ok: sm.turnFails + (sm.deaths.stall || 0) === 0 });
  }
  if (g.stopDistM !== undefined) items.push({ k: `적색 정차 거리 평균 ≤ ${g.stopDistM}m (정차 ${sm.stopN}회)`, v: sm.stopDistMean, ok: sm.stopDistMean !== null && sm.stopDistMean <= g.stopDistM });
  if (g.reactionSec !== undefined) items.push({ k: `녹색 출발 반응 ≤ ${g.reactionSec}초 (${sm.reactionN}회)`, v: sm.reactionMean, ok: sm.reactionMean !== null && sm.reactionMean <= g.reactionSec });
  if (g.collisionsPerKm !== undefined) items.push({ k: `충돌 ≤ ${g.collisionsPerKm}/km`, v: sm.collisions / Math.max(1e-6, sm.km), ok: sm.collisions / Math.max(1e-6, sm.km) <= g.collisionsPerKm });
  return { pass: items.every((i) => i.ok), items };
}

// 브라우저 기본 평가기: 순차 실행 + 프레임 양보 (카메라 단계는 SceneView 필요)
export function browserEvaluator(view, trainer) {
  return async (jobs, onProgress) => {
    const out = [];
    for (const j of jobs) {
      let ep = new EvoEpisode(j.params, j.seed, j.stage, view, j.opts || {});
      while (!ep.done) {
        while (trainer.paused && trainer.running) await sleep(100);
        if (!trainer.running) throw new StopSignal();
        const t0 = performance.now();
        while (!ep.done && performance.now() - t0 < CONFIG.evo.sliceMs) ep.run(8);
        await yieldFrame();
      }
      out.push(ep.result());
      ep.dispose(); ep = null;            // 월드·센서·이미지 버퍼 참조 해제 (모바일 메모리 누수 방지)
      onProgress && onProgress(out.length);
    }
    return out;
  };
}

// --------------------------------------------------------------- ES 엔진 ----
export class EvoTrainer {
  constructor(view = null, evaluator = null) {
    this.view = view;
    this.evaluate = evaluator || browserEvaluator(view, this);
    this.running = false; this.paused = false;
    this.onUpdate = null; this.onSave = null; this.onLog = null;
    this.autoPromote = true;
    this.reset();
  }

  reset(stage = 1) {
    const E = CONFIG.evo;
    this.n = paramCount();
    this.stage = stage;
    this.theta = EvoBrain.randomParams(makeGauss(E.initSeed), STAGES[stage].inputs);
    this._setStageState();
    this.gen = 0; this.stageGen = 0; this.harsh = CONFIG.evo.harshStart ?? 1;
    this.history = []; this.archive = []; this.graduations = [];
    this.champion = null; this.lastGen = null; this.progress = null;
    this.totalEpisodes = 0; this.totalSimSec = 0; this.totalWallSec = 0;
  }
  _setStageState() {
    this.harsh = STAGES[this.stage].strictStart ?? CONFIG.evo.harshStart ?? 1;
    this.rampStreak = 0;
    this.idx = trainableIndices(STAGES[this.stage].inputs);
    this.m = new Float32Array(this.idx.length); this.v = new Float32Array(this.idx.length); this.t = 0;
  }
  get championParams() { return this.champion ? this.champion.params : this.theta; }
  get stageInfo() { return STAGES[this.stage]; }

  // 실제 적용되는 세대 규모: 모바일 경량 모드면 개체 12(대칭 6쌍)·학습 시나리오 2·검증 시드 4 (졸업 시험 8·게이트 50은 그대로)
  get eff() {
    const E = CONFIG.evo, L = E.mobileLite ? E.lite : null;
    return { population: L ? L.population : E.population, scenarios: L ? L.scenarios : E.scenarios, valSeeds: L ? E.valSeeds.slice(0, L.valSeeds) : E.valSeeds, restMs: L ? L.restMs : 0 };
  }
  trainSeeds(gen) { const E = CONFIG.evo; return Array.from({ length: this.eff.scenarios }, (_, k) => (E.seedBase + gen * 7919 + k * 104729 + this.stage * 1000003) >>> 0); }
  valSeeds() { return this.eff.valSeeds.map((s) => (s + this.stage * 1000003) >>> 0); }
  testSeeds() { return CONFIG.evo.testSeeds.map((s) => (s + this.stage * 1000003) >>> 0); }
  // 졸업 게이트: 학습·검증·시험에 쓰지 않은 처음 보는 시드 50개
  gateSeeds() { return Array.from({ length: CONFIG.evo.gateSeeds }, (_, i) => (123457 + i * 7919 + this.stage * 1000003) >>> 0); }

  async start() {
    if (this.running) { this.paused = false; return; }
    this.running = true; this.paused = false;
    const saved = rng.getState();
    try {
      while (this.running) {
        await this.generation();
        // 모바일: 세대마다 짧은 휴식 → 발열 스로틀링·UI 멈춤 완화
        if (this.eff.restMs) await sleep(this.eff.restMs);
      }
    }
    catch (e) { if (!(e instanceof StopSignal)) throw e; }
    finally { rng.setState(saved); this.running = false; this.progress = null; this.onUpdate && this.onUpdate(); }
  }
  pause() { this.paused = true; this.onUpdate && this.onUpdate(); }
  resume() { this.paused = false; this.onUpdate && this.onUpdate(); }
  stop() { this.running = false; }

  async generation() {
    const E = CONFIG.evo, N = this.eff.population, half = N >> 1, sigma = E.sigma, T = this.idx.length, idx = this.idx;
    const g = this.gen, stage = this.stage, seeds = this.trainSeeds(g);
    const tWall = performance.now();
    const gauss = makeGauss(E.noiseSeed + g * 1000003);
    const eps = Array.from({ length: half }, () => { const e = new Float32Array(T); for (let i = 0; i < T; i++) e[i] = gauss(); return e; });
    const cand = (k) => { const p = this.theta.slice(), e = eps[k >> 1], sg = k & 1 ? -sigma : sigma; for (let i = 0; i < T; i++) p[idx[i]] += sg * e[i]; return p; };
    this.progress = { gen: g, phase: '변이 개체 평가', done: 0, total: N * seeds.length };
    const jobs = [];
    const harsh = this.harsh;   // 학습 시나리오 채점 엄격도 (검증·졸업 시험은 항상 1)
    for (let k = 0; k < N; k++) { const p = cand(k); for (const sd of seeds) jobs.push({ k, params: p, seed: sd, stage, opts: { strict: harsh, train: true } }); }
    const res = await this._evalJobs(jobs);
    const fit = new Float64Array(N), byK = Array.from({ length: N }, () => []);
    res.forEach((r, i) => { fit[jobs[i].k] += r.score; byK[jobs[i].k].push(r); });
    let bi = 0; for (let k = 1; k < N; k++) if (fit[k] > fit[bi]) bi = k;
    const bestParams = cand(bi);
    // 순위 정형화 → 대칭 쌍 기울기 → Adam
    const order = Array.from({ length: N }, (_, k) => k).sort((a, b) => fit[a] - fit[b]);
    const util = new Float64Array(N); order.forEach((k, r) => { util[k] = r / (N - 1) - 0.5; });
    const grad = new Float32Array(T);
    for (let p = 0; p < half; p++) { const c = (util[2 * p] - util[2 * p + 1]) / (N * sigma), e = eps[p]; for (let i = 0; i < T; i++) grad[i] += c * e[i]; }
    this.t++;
    const b1 = 0.9, b2 = 0.999, lr = E.learningRate, l2 = E.l2, c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    for (let i = 0; i < T; i++) {
      const th = this.theta[idx[i]], gi = grad[i] - l2 * th;
      this.m[i] = b1 * this.m[i] + (1 - b1) * gi; this.v[i] = b2 * this.v[i] + (1 - b2) * gi * gi;
      this.theta[idx[i]] = th + (lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + 1e-8);
    }
    // 고정 검증 시드 8개: 갱신된 평균 θ (기본 모델) + 세대 최고 개체
    this.progress.phase = '검증 (평균 θ · 최고 개체)';
    const vs = this.valSeeds(), thetaCopy = this.theta.slice();
    const vres = await this._evalJobs([...vs.map((sd) => ({ params: thetaCopy, seed: sd, stage })), ...vs.map((sd) => ({ params: bestParams, seed: sd, stage }))]);
    const vMean = summarize(vres.slice(0, vs.length)), vBest = summarize(vres.slice(vs.length));
    let newChamp = false;
    for (const [sm, params, from] of [[vMean, thetaCopy, '평균 θ'], [vBest, bestParams, '세대 최고 개체']]) {
      if (!this.champion || sm.score > this.champion.score) { this.champion = { params, score: sm.score, gen: g, stage, from, val: sm }; newChamp = true; }
    }
    // 졸업 파이프라인: 검증 8 통과 → 처음 보는 시험 시드 8 → (gate50) 처음 보는 게이트 시드 50, 전부 통과해야 졸업
    //  후보: 평균 θ, 그다음 챔피언 (1단계 실측: 챔피언이 0/50 이탈로 평균 θ보다 강건)
    let grad8 = null;
    const gc = graduationCheck(stage, vMean);
    const cands = [];
    if (gc.pass) cands.push(['평균 θ', thetaCopy]);
    if (newChamp && this.champion && graduationCheck(stage, this.champion.val).pass && this.champion.params !== thetaCopy) cands.push(['챔피언', this.champion.params]);
    for (const [cname, cp] of cands) {
      this.progress.phase = `졸업 시험: ${cname} · 처음 보는 시드 8개`;
      const ts = summarize(await this._evalJobs(this.testSeeds().map((sd) => ({ params: cp, seed: sd, stage }))));
      const tc = graduationCheck(stage, ts);
      grad8 = { who: cname, val: gc, test: tc, testSummary: ts };
      if (!tc.pass) continue;
      let gate = null;
      if (STAGES[stage].gate50) {
        this.progress.phase = `졸업 게이트: ${cname} · 처음 보는 시드 ${CONFIG.evo.gateSeeds}개`;
        const gs = summarize(await this._evalJobs(this.gateSeeds().map((sd) => ({ params: cp, seed: sd, stage }))));
        gate = { summary: gs, check: graduationCheck(stage, gs) };
        grad8.gate = gate.check; grad8.gateSummary = gs;
        if (!gate.check.pass) { this.onLog && this.onLog(`졸업 게이트 불합격 (${cname}, 세대 ${g}): 50시드 실패 ${gs.failures} · 이탈 ${gs.departures} · 신호 위반 ${gs.redRuns}`); continue; }
      }
      const fin = gate ? gate.summary : ts;
      this.graduations.push({ stage, gen: g, stageGen: this.stageGen, at: Date.now(), who: cname, val: vMean, test: ts, gate: gate ? gate.summary : null, params: cp.slice() });
      this.onLog && this.onLog(`🎓 ${STAGES[stage].name} 졸업 (세대 ${g}, ${cname}): ${gate ? `처음 보는 ${CONFIG.evo.gateSeeds}시드` : '시험 8시드'} 실패 ${fin.failures} · 차선 오차 ${fin.laneErrCm.toFixed(1)}cm · 평균 ${fin.dist.toFixed(0)}m`);
      break;
    }
    const all = res;
    const deaths = {}; for (const r of all) deaths[r.death] = (deaths[r.death] || 0) + 1;
    const sec = (performance.now() - tWall) / 1000; this.totalWallSec += sec;
    // 엄격도 상승: 학습 시나리오 평균 주행이 기준(harshRampDist)을 넘으면 채점을 조인다 → 최종 1 = 단계 기준 (검증은 처음부터 1)
    const trainDist = all.reduce((s, r) => s + r.dist, 0) / all.length;
    //  현재 엄격도에서 최근 harshRampStreak 세대 연속 기준 통과 시에만 한 단계 조임 (급상승 방지)
    this.rampStreak = trainDist >= (STAGES[stage].rampDist ?? CONFIG.evo.harshRampDist) ? (this.rampStreak || 0) + 1 : 0;
    if (this.harsh < 1 && CONFIG.evo.harshRamp && this.rampStreak >= CONFIG.evo.harshRampStreak) { this.harsh = Math.min(1, +(this.harsh + CONFIG.evo.harshRampStep).toFixed(3)); this.rampStreak = 0; this.onLog && this.onLog(`학습 채점 엄격도 → ${this.harsh}`); }
    const rec = {
      gen: g, stage, stageGen: this.stageGen, harsh, best: fit[bi], mean: fit.reduce((a, b) => a + b, 0) / N,
      valMean: vMean.score, valBest: vBest.score, champ: this.champion.score, newChamp,
      vm: { stopDistMean: vMean.stopDistMean, stopN: vMean.stopN, reactionMean: vMean.reactionMean, reactionN: vMean.reactionN, failures: vMean.failures, dist: vMean.dist, laneErrCm: vMean.laneErrCm, departures: vMean.departures, corr: vMean.corr, corrFF: vMean.corrFF, recoveryMax: vMean.recoveryMax, deaths: vMean.deaths, redRuns: vMean.redRuns, turnsOk: vMean.turnsOk, turnFails: vMean.turnFails, collisions: vMean.collisions, km: vMean.km },
      dist: all.reduce((s, r) => s + r.dist, 0) / all.length, deaths, sec: +sec.toFixed(1), simSec: +all.reduce((s, r) => s + r.time, 0).toFixed(1), seeds,
      gradCheck: gc.items.map((i) => ({ k: i.k, v: i.v, ok: i.ok })), grad: grad8 ? { who: grad8.who, testPass: grad8.test.pass, test: grad8.test.items.map((i) => ({ k: i.k, v: i.v, ok: i.ok })), gatePass: grad8.gate ? grad8.gate.pass : null, gate: grad8.gate ? grad8.gate.items.map((i) => ({ k: i.k, v: i.v, ok: i.ok })) : null } : null,
    };
    this.history.push(rec); this.lastGen = rec;
    this.gen++; this.stageGen++;
    this.progress = null;
    const graduatedNow = this.graduations.length && this.graduations[this.graduations.length - 1].gen === g;
    if (graduatedNow && this.autoPromote && stage < MAX_STAGE) this.seedStage(stage + 1, this.graduations[this.graduations.length - 1].params);
    this.onUpdate && this.onUpdate();
    if (this.onSave && (this.gen % CONFIG.evo.autosaveEvery === 0 || newChamp)) { try { await this.onSave(this.serialize()); } catch { /* 저장 실패는 학습을 막지 않음 */ } }
    return rec;
  }

  async _evalJobs(jobs) {
    const out = await this.evaluate(jobs, (d) => { if (this.progress) { this.progress.done = d; this.onUpdate && this.onUpdate(); } });
    for (const r of out) { this.totalEpisodes++; this.totalSimSec += r.time; }
    return out;
  }

  // 지정 가중치로 단계 시작 (예: 1단계 챔피언 → 2단계). 이전 단계에 없던 입력 묶음의 첫 층 가중치는 0
  //  → 시작 직후 출력은 이전 단계 모델과 완전히 같고, 새 센서(카메라·망원·회전 명령)의 영향은 진화로만 생긴다
  seedStage(stage, params, from = '계승') {
    if (!STAGES[stage]) return false;
    this.archive.push({ stage: this.stage, gen: this.gen, champion: this.champion ? { score: this.champion.score, gen: this.champion.gen, params: this.champion.params } : null, theta: this.theta.slice() });
    this.theta = params.slice();
    const prev = new Set(stage > 1 ? STAGES[stage - 1].inputs : []);
    for (const k of STAGES[stage].inputs) if (!prev.has(k)) zeroInputColumns(this.theta, k);
    this.stage = stage; this.stageGen = 0; this.champion = null; this.rampStreak = 0;
    this._setStageState();
    this.onLog && this.onLog(`⬆ ${STAGES[stage].name} 시작 (${from}): 새 입력 ${STAGES[stage].inputs.filter((k) => !prev.has(k)).join(', ')} 가중치 0`);
    return true;
  }

  // 다음 단계로 승격: 평균 θ 그대로 계승 (새 입력 묶음의 첫 층 가중치는 0 → 승격 직후 행동 동일)
  promote(toStage = this.stage + 1) {
    if (toStage > MAX_STAGE || toStage <= this.stage) return false;
    this.archive.push({ stage: this.stage, gen: this.gen, champion: this.champion ? { score: this.champion.score, gen: this.champion.gen, params: this.champion.params } : null, theta: this.theta.slice() });
    const prev = new Set(STAGES[this.stage].inputs);
    for (const k of STAGES[toStage].inputs) if (!prev.has(k)) zeroInputColumns(this.theta, k);   // 이미 0이지만 명시적으로 보장
    this.stage = toStage; this.stageGen = 0; this.champion = null;
    this._setStageState();
    this.onLog && this.onLog(`⬆ ${STAGES[toStage].name} 시작: 평균 θ 계승, 새 입력 ${STAGES[toStage].inputs.filter((k) => !prev.has(k)).join(', ')} 가중치 0에서 출발`);
    return true;
  }

  serialize() {
    return {
      v: 3, harsh: this.harsh, rampStreak: this.rampStreak || 0, gen: this.gen, stage: this.stage, stageGen: this.stageGen, t: this.t, theta: f32ToB64(this.theta), m: f32ToB64(this.m), v2: f32ToB64(this.v),
      history: this.history, totals: { ep: this.totalEpisodes, sim: this.totalSimSec, wall: this.totalWallSec },
      champion: this.champion ? { ...this.champion, params: f32ToB64(this.champion.params) } : null,
      graduations: this.graduations.map((g) => ({ ...g, params: f32ToB64(g.params) })),
      archive: this.archive.map((a) => ({ ...a, theta: f32ToB64(a.theta), champion: a.champion ? { ...a.champion, params: f32ToB64(a.champion.params) } : null })),
    };
  }
  // 저장 상태 복원. v2(1298입력·단계 번호 1/2/3/4) 상태는 v3(270입력·단계 1/2a=2/2b=3/4/5)로 자동 변환
  //  (카메라·망원 가중치는 버림 → 2단계 진행분은 시각 입력을 처음부터 다시 배움, Adam 상태 초기화)
  deserialize(s) {
    if (s.v !== 2 && s.v !== 3) throw new Error('구버전(v1) 진화 상태라 현재 엔진에서 이어갈 수 없습니다 (백지에서 시작)');
    const old = s.v === 2;
    const P = (b64) => { const a = b64ToF32(b64); return old ? migrateV2(a).params : a; };
    const st = (n) => (old && n >= 2 ? n + 1 : n);
    const th = P(s.theta);
    if (th.length !== this.n) throw new Error('저장된 진화 상태의 신경망 구조가 다릅니다');
    // 저장된 엄격도가 단계의 출발 엄격도보다 낮으면 출발값으로 올림 (이어서 진화할 때 새 설정 반영)
    this.stage = st(s.stage); this._setStageState(); this.harsh = Math.max(s.harsh ?? 1, STAGES[this.stage].strictStart ?? 0); this.rampStreak = s.rampStreak || 0;
    this.theta = th; this.gen = s.gen; this.stageGen = s.stageGen || 0;
    if (!old) { this.m = b64ToF32(s.m); this.v = b64ToF32(s.v2); this.t = s.t; }
    this.history = s.history || []; this.lastGen = this.history[this.history.length - 1] || null;
    this.champion = s.champion ? { ...s.champion, stage: st(s.champion.stage), params: P(s.champion.params) } : null;
    this.graduations = (s.graduations || []).map((g) => ({ ...g, stage: st(g.stage), params: P(g.params) }));
    this.archive = (s.archive || []).map((a) => ({ ...a, stage: st(a.stage), theta: P(a.theta), champion: a.champion ? { ...a.champion, params: P(a.champion.params) } : null }));
    const T = s.totals || {}; this.totalEpisodes = T.ep || 0; this.totalSimSec = T.sim || 0; this.totalWallSec = T.wall || 0;
    this.migratedFromV2 = old;
  }
  adoptChampion(params, meta = {}) {
    const st = meta.stage && STAGES[meta.stage] ? meta.stage : this.stage;
    if (st !== this.stage) { this.stage = st; }
    this.champion = { params, score: meta.score ?? -Infinity, gen: meta.gen ?? this.gen, stage: st, from: '불러온 파일' };
    this.theta = params.slice(); this._setStageState();
  }
}

// 새 입력 묶음의 첫 층 가중치 열을 0으로 (첫 층 [64 × 1298] 행 우선)
function zeroInputColumns(theta, seg) {
  const L0 = EVO_IN, H = EVO_LAYERS[1], [a, b] = SEG[seg];
  for (let j = 0; j < H; j++) for (let i = a; i < b; i++) theta[j * L0 + i] = 0;
}

class StopSignal extends Error {}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ch = null, queue = [];
function yieldFrame() {
  if (typeof MessageChannel === 'undefined' || typeof window === 'undefined') return new Promise((r) => setTimeout(r, 0));
  if (!ch) { ch = new MessageChannel(); ch.port1.onmessage = () => { const q = queue; queue = []; q.forEach((f) => f()); }; }
  return new Promise((r) => { queue.push(r); ch.port2.postMessage(0); });
}
