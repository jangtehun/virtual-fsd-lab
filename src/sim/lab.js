// ============================================================================
//  연구소 컨트롤러: 모드 전환, 시뮬레이션 루프, 데이터 수집, 학습, DAgger, 피드백, 평가, 저장
//
//  모드
//   expert  : 전문가 시범 주행 (기록 없음)
//   collect : 전문가 데이터 수집 (DART 차선 복귀 집중 수집, 초기 오프셋, NPC 데이터 동시 수집)
//   auto    : 자율주행 (AI 출력만으로 제어, 전문가 개입 없음, 학습 없음)
//   dagger  : DAgger 반복 학습 주행 (AI 운전 + 전문가는 레이블만 계산 + 사고 피드백)
//   replay  : 사고 직전 상황 재연 → 전문가 시범 데이터 (DAgger 피드백의 일부)
//   bench   : 고정 시드 벤치마크 평가 (학습 없음)
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { CONFIG } from '../config.js';
import { rng } from '../util/math.js';
import { World } from '../world/world.js';
import { expertAction, planLaneChange, extractPerceptionLabels } from '../agents/expert.js';
import { Navigator } from '../agents/navigator.js';
import { NPCController, npcFeatures } from '../agents/npcBrain.js';
import { SensorSuite, IMG_SIZE, VEC_N, RANGING_IN, STATE_IN, IMG_W, IMG_H, WIDE_SIZE, TELE_SIZE, TELE_W, TELE_H } from '../sensors/sensorSuite.js';
import { dartStep, idleKeepProb } from '../agents/dartRecovery.js';
import { EvoTrainer, EvoEpisode } from '../ai/evoTrainer.js';
import { EvoBrain, EVO_IN, EVO_RANGING_N, buildEvoInput, brainFromJSON } from '../ai/evoBrain.js';
import { STAGES } from '../ai/scenarios.js';
import { FutureLabeler } from '../ml/futureLabels.js';
import { maskedVec, setInputAblation, getInputAblation } from '../ml/ablation.js';
import { hasAccelHead } from '../ml/models.js';
import { createAIModel, createNPCModel, extractMLP, NPC_FEAT_N, AI_OUT_N, AI_FUT_IDX, AI_MODEL_FORMAT, aiModelCompatible, aiModelLegacyStage4 } from '../ml/models.js';
import { Dataset, SOURCE } from '../ml/dataset.js';
import { train } from '../ml/trainer.js';
import { saveModelVersion, loadModelVersion, listVersions, deleteModelVersion } from '../ml/modelStore.js';
import { db, requestPersistence } from '../storage/db.js';
import { DriveMetrics } from './metrics.js';
import { IncidentRecorder } from './incidents.js';
import { rolloutPath } from '../world/vehicle.js';
import { prof } from '../util/prof.js';
import { GradCAM } from '../ml/saliency.js';
import { hybridSteer, newLateralState, turnBlend } from './lateralController.js';

const AI_MODES = new Set(['auto', 'dagger', 'bench']);

// 멀티태스크 출력 [3..9] → AI 내부 인식 상태
import { loadPPOModel, PPOWatch, PPOEvaluator, PPO_MODELS } from '../rl/ppoWatch.js';

export function decodePerception(out) {
  if (!out || out.length < AI_OUT_N) return null;
  const light = out.slice(6, 10);
  let k = 0;
  for (let i = 1; i < 4; i++) if (light[i] > light[k]) k = i;
  return { lane: out[3] * 1.5, curv: out[4], ttc: out[5], light, lightClass: k, lightConf: light[k] };
}
export const MODE_LABEL = {
  idle: '대기', expert: '전문가 시범 주행', collect: '전문가 데이터 수집', auto: '자율주행 (AI 단독)',
  dagger: 'DAgger 반복 학습 주행', replay: '사고 재연 · 전문가 시범', bench: '벤치마크 평가',
  evowatch: '자가진화 챔피언 주행', evolve: '자가진화 진행 중', evotrack: '1단계 코스 관전 (챔피언 세대 730)', ppowatch: 'V3 PPO 정책 관전 (물리 센서만)',
};

// 벤치마크 집계 (tests/rebench·BC 4단계 기준선과 같은 정의): 사건 = 충돌 + 신호 위반 + 도로 이탈 + 차선 이탈
export function benchAggregate(runs) {
  const km = runs.reduce((x, r) => x + r.distance, 0) / 1000 || 1e-9, sum = (k) => runs.reduce((x, r) => x + (r[k] || 0), 0);
  const le = runs.map((r) => r.laneErrMean).filter((x) => x !== null && x !== undefined);
  const r2 = (x) => Math.round(x * 100) / 100;
  return {
    runs: runs.length, km: r2(km), mPerRun: Math.round((km * 1000) / Math.max(1, runs.length)),
    eventsKm: r2((sum('collisions') + sum('redLights') + sum('offroads') + sum('laneDepartures')) / km),
    laneKm: r2(sum('laneDepartures') / km), offKm: r2(sum('offroads') / km), redKm: r2(sum('redLights') / km), colKm: r2(sum('collisions') / km),
    laneErrCm: le.length ? Math.round((le.reduce((a, b) => a + b, 0) / le.length) * 1000) / 10 : null,
    turns: `${sum('turnsOk')}/${sum('turnsOk') + sum('missedTurns')}`, stalls: sum('stalls'),
  };
}

export class Lab {
  constructor(view) {
    this.view = view;
    this.world = view.world;
    this.sensors = new SensorSuite();
    this.nav = new Navigator();
    this.npcCtl = new NPCController();
    this.world.npcController = this.npcCtl;
    this.aiDS = new Dataset('ai-data', { imgSize: IMG_SIZE, teleSize: TELE_SIZE, vecDim: VEC_N, outDim: AI_OUT_N, cap: CONFIG.data.datasetMax });
    this.npcDS = new Dataset('npc-data', { vecDim: NPC_FEAT_N, outDim: 3, cap: CONFIG.npc.datasetMax });
    this.aiModel = createAIModel();
    this.dartStats = { total: 0, dart: 0 };   // 수집 중 기록 프레임 / DART 복귀 프레임 (비율 20~25% 유지)
    this.futLabels = new FutureLabeler(this.aiDS, AI_FUT_IDX);   // 미래 조향 레이블(0.4·0.8초 뒤) 채우기
    setInputAblation(CONFIG.train.blockedInputs);   // 새 모델: 베끼기 차단 입력 (설정 기본값)
    this.aiVersion = 0;          // 0 = 무학습 초기 모델
    this.aiFineTunes = 0;        // 저장 후 즉시 교정 학습 횟수
    this.npcVersion = 0;
    this.mode = 'expert';
    this.paused = false;
    this.timeScale = 1;
    this.metrics = new DriveMetrics();
    this.recorder = new IncidentRecorder();
    this.incidents = [];
    this.busy = null;            // 학습 등 진행 중 작업 표시
    this.blocking = false;       // true면 시뮬레이션 정지 (즉시 교정 학습 중)
    this.trainProgress = null;
    this.log = [];
    this.tick = 0;
    this.acc = 0;
    this.lastObs = null;
    this.aiOut = new Array(AI_OUT_N).fill(0);
    this.aiPerc = null;          // AI 보조 헤드 추론 (내부 인식): { lane, curv, ttc, light[4] }
    this.perc = null;            // 같은 순간의 보조 인지 정답 (평가/표시용, AI 입력 아님)
    this.gradcam = new GradCAM();
    this.saliency = { on: true, target: 'auto' };   // AI 시선 히트맵 설정
    this.sal = null;             // 최근 히트맵 { map, h, w, label, target }
    this._lastSal = 0;
    this.label = null;
    this.noise = new Map();
    this.waiters = [];
    this.daggerAdded = 0;
    this.collectAddedNPC = 0;
    this.settings = {
      instantFineTune: CONFIG.feedback.instantFineTune,
      replayDemo: CONFIG.feedback.replayDemo,
      aiLaneChanges: true,
      fromScratch: false,
      epochs: CONFIG.train.epochs,
      collectTarget: CONFIG.data.collectTarget,
      autoRounds: 5,
    };
    this.state = {
      lossHistory: [],       // {model:'ai'|'npc', version, epoch, train, val}
      evalRecords: [],       // 벤치마크 결과
      best: { distance: 0, version: null, at: null },
      round: 0,              // DAgger/학습 회차
      totals: { aiDistance: 0, incidents: 0 },
      weakness: {},
      currentAI: 0, currentNPC: 0,
      incidentLog: [],
    };
    this.sensorEvery = Math.max(1, Math.round(CONFIG.sim.physicsHz / CONFIG.sensors.sensorHz));
    this.recordEvery = Math.max(1, Math.round(CONFIG.sensors.sensorHz / CONFIG.data.recordHz));
    this.sensorTicks = 0;
    this.prof = prof;
    this._lastCamPreview = 0;
    // 자가진화 엔진 (OpenAI-ES): 별도 월드 인스턴스에서 개체 평가, 같은 SceneView로 센서 카메라만 렌더
    this.engine = CONFIG.engine;
    this.evo = new EvoTrainer(view);
    this.evo.onSave = (st) => db.put('kv', 'evo-state', st);
    this.evoBrain = null;            // 챔피언 관전용 뇌
    this._evoX = new Float32Array(EVO_IN);
    this.evoWatch = { runs: 0, deaths: {}, dist: 0, best: 0 };
    this.respawnEgo(false);
  }

  // ------------------------------------------------------ 자가진화 제어 ----
  setEngine(engine) {
    if (engine === this.engine) return;
    if (engine === 'bc' && this.evo.running) this.evo.pause();
    if (this.mode === 'evowatch' || this.mode === 'evolve' || (engine === 'evo' && (AI_MODES.has(this.mode) || this.mode === 'collect' || this.mode === 'replay'))) this.setMode('expert');
    if (engine !== 'ppo' && this.mode === 'ppowatch') this.setMode('expert');
    if (engine !== 'ppo' && this.ppoEval && this.ppoEval.running) this.ppoEval.cancel = true;
    this.engine = CONFIG.engine = engine;
    this.notify(`엔진: ${{ evo: '자가진화 AI (RL/ES)', bc: '기존 모방학습 (BC)', ppo: 'V3 PPO (물리 센서 · BC + PPO)' }[engine]}`);
  }
  // 진화 시작/재개: 메인 시뮬레이션은 멈춤 (전역 센서 난수열을 진화 에피소드가 독점 → 같은 시드 = 같은 노이즈)
  startEvolution() {
    if (this.busy) { this.notify('다른 작업 중에는 진화를 시작할 수 없습니다.', 'warn'); return; }
    this.setMode('evolve');
    this.paused = true;
    this._wakeLock(true);
    if (this.evo.running) this.evo.resume();
    else this.evo.start().catch((e) => { this.notify('진화 오류: ' + e.message, 'err'); console.error(e); }).finally(() => this._wakeLock(false));
  }
  // 2a단계 시작: 1단계 공식 챔피언(1차선 극악 코스, 세대 730: 처음 보는 50시드 이탈 0 · 4.6cm) 가중치 계승
  //  새 입력(회전 명령·카메라 8×8 흑백·망원 신호 6×6) 가중치는 0 → 시작 직후 1단계와 같은 조향
  async startStage2FromChampion() {
    if (this.evo.running && !this.evo.paused) { this.notify('진화를 일시정지한 뒤 시작하세요', 'warn'); return false; }
    const res = await fetch('evo/stage1-champion-gen730.json');
    if (!res.ok) throw new Error('1단계 챔피언 파일을 불러오지 못했습니다 (' + res.status + ')');
    const params = brainFromJSON(await res.json());
    this.evo.seedStage(2, params, '1단계 챔피언 세대 730');
    return true;
  }
  // ------------------------------------------------ V3 PPO 관전·평가 ----
  //  챔피언(또는 후보) Actor만 불러와 처음 보는 블라인드 시드(900000~)에서 운전. 교관·전문가 조종 없음.
  async ppoModel(key = 'champion') {
    this._ppoModels = this._ppoModels || {};
    if (!this._ppoModels[key]) this._ppoModels[key] = await loadPPOModel(key);
    return this._ppoModels[key];
  }
  async startPPOWatch(key = 'champion', level = 1) {
    if (this.evo.running && !this.evo.paused) this.evo.pause();
    const model = await this.ppoModel(key);
    if (this.mode !== 'ppowatch' && this.mode !== 'evotrack') this._cityWorld = this.world;
    if (this.mode === 'evotrack') { this.trackWatch = null; }
    this.setMode('ppowatch');
    this.ppoWatch = new PPOWatch(model, level);
    this._showPPOWorld();
    return model;
  }
  _showPPOWorld() {
    const W = this.ppoWatch; if (!W) return;
    this.world = W.world;
    const net = W.world.network;
    this.view.setTrackScene(net.intersections.length ? null : net);   // 코스(L1·L2)는 코스 메시, 도시(L3)는 도시 메시
    this.view.snapCamera && this.view.snapCamera();
    this.lastObs = null;
  }
  async runPPOEval(key = 'champion', levels = [1, 2, 3], n = 50, onProgress) {
    if (this.ppoEval && this.ppoEval.running) { this.ppoEval.cancel = true; return null; }
    const model = await this.ppoModel(key);
    this.ppoEval = new PPOEvaluator(model, levels, n);
    this.ppoEval.key = key;
    return this.ppoEval.run(onProgress);
  }

  // ---------------------------------------- 1단계 코스 관전 (공식 챔피언) ----
  //  1단계 공식 챔피언(세대 730)이 '처음 보는' 1차선 급커브 코스(졸업 게이트 시드)에서 운전하는 모습을 3D로 보여 줌.
  //  진화 에피소드와 같은 센서·채점으로 진행하며, 한 코스가 끝나면(60초 완주 또는 이탈) 다음 코스로 넘어간다.
  async startTrackWatch() {
    if (this.evo.running && !this.evo.paused) this.evo.pause();
    const res = await fetch('evo/stage1-champion-gen730.json');
    if (!res.ok) throw new Error('1단계 챔피언 파일을 불러오지 못했습니다 (' + res.status + ')');
    const params = brainFromJSON(await res.json());
    if (this.mode !== 'evotrack') this._cityWorld = this.world;
    this.setMode('evotrack');
    this.trackWatch = { params, k: 0, runs: [], ep: null };
    this._nextTrackEp();
  }
  _nextTrackEp() {
    const T = this.trackWatch, k = T.k++;
    const seed = (123457 + (k % 50) * 7919 + 1000003) >>> 0;   // 졸업 게이트의 처음 보는 코스 50개를 차례로
    T.ep = new EvoEpisode(T.params, seed, 1, null);
    T.course = (k % 50) + 1; T.acc = 0;
    this.world = T.ep.world;
    this.view.setTrackScene(T.ep.world.network);
    this.view.snapCamera && this.view.snapCamera();
    this.lastObs = null;
  }
  _stepTrackWatch(realDt) {
    const T = this.trackWatch;
    if (!T || !T.ep) return;
    T.acc = Math.min(T.acc + Math.min(realDt, 0.1) * this.timeScale, 0.5);
    const dt = CONFIG.sim.dt, n = Math.floor(T.acc / dt);
    if (n > 0) { T.ep.run(n); T.acc -= n * dt; }
    if (T.ep.done) {
      const r = T.ep.result();
      T.runs.push({ course: T.course, dist: r.dist, laneErr: r.laneErr, death: r.death });
      const DL = { timeout: '60초 완주', departure: '차선 이탈', offroad: '도로 이탈', wrongway: '역주행·중앙선', stall: '저속 정체', collision: '충돌' };
      this.notify(`코스 #${T.course}: ${DL[r.death] || r.death} · ${r.dist.toFixed(0)}m · 평균 차선 오차 ${((r.laneErr || 0) * 100).toFixed(1)}cm`, r.death === 'timeout' ? 'ok' : 'warn');
      this._nextTrackEp();
    }
  }

  pauseEvolution() { this.evo.pause(); this._wakeLock(false); this.notify(`진화 일시정지 (세대 ${this.evo.gen})`); }
  // 화면 꺼짐 방지 (Screen Wake Lock): 진화 중에만 유지. 탭이 가려지면 브라우저가 자동 해제하므로 다시 보이면 재요청
  async _wakeLock(on) {
    try {
      if (!on) { if (this._wl) { const w = this._wl; this._wl = null; await w.release(); } return; }
      if (this._wl || typeof navigator === 'undefined' || !navigator.wakeLock || document.visibilityState !== 'visible') return;
      this._wl = await navigator.wakeLock.request('screen');
      this._wl.addEventListener('release', () => { this._wl = null; });
      if (!this._wlHooked) {
        this._wlHooked = true;
        document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && this.mode === 'evolve' && this.evo.running && !this.evo.paused) this._wakeLock(true); });
      }
    } catch (e) { if (!this._wlWarned) { this._wlWarned = true; this.notify('화면 꺼짐 방지를 켜지 못했습니다 (' + e.message + '). 화면 자동 잠금을 끄고 진행하세요', 'warn'); } }
  }

  // 현재 챔피언 관전: 진화는 일시정지, 메인 월드에서 챔피언 뇌가 운전
  // 관전: which = 'champion'(기본) | 'mean'(평균 θ = 기본 주행·계승 모델)
  watchChampion(which = 'champion') {
    if (this.evo.running && !this.evo.paused) this.evo.pause();
    this._setEvoBrain(which === 'mean' ? this.evo.theta : this.evo.championParams, this.evo.stage);
    this.evoWatch = { runs: 0, deaths: {}, dist: 0, best: 0, cur: 0, which };
    this.setMode('evowatch');
    const c = this.evo.champion;
    this.notify(which === 'mean' ? `평균 θ 주행 (${STAGES[this.evo.stage].name}, 세대 ${this.evo.gen})` : c ? `챔피언 주행: ${STAGES[c.stage].name} 세대 ${c.gen} ${c.from} (검증 점수 ${c.score.toFixed(1)})` : '아직 챔피언 없음 → 현재 평균 θ로 주행');
  }
  loadEvoBrain(params, meta) {
    this.evo.adoptChampion(params, meta);
    if (this.mode === 'evowatch') this._setEvoBrain(params, this.evo.stage);
  }
  // 자가진화 뇌 장착 (단계의 입력 묶음만 사용). 센서 입력 구성은 진화 에피소드와 동일
  _setEvoBrain(params, stage) {
    this.evoBrain = new EvoBrain(params.slice(), STAGES[stage].inputs);
    this.evoInputs = STAGES[stage].inputs; this._evoPrevR = null;
  }
  _evoAct(o) {
    const r = o.vec.subarray(0, EVO_RANGING_N);
    buildEvoInput({ ranging: r, prevRanging: this._evoPrevR, speed: o.imu.speed, navTurn: this.nav.turnCmd, image: o.image }, this.evoInputs, this._evoX);
    this._evoPrevR = Float32Array.from(r);
    return this.evoBrain.act(this._evoX);
  }
  // BC 4단계 기준선과 같은 8개 시드(20261124 + k·7919)·90초·8배속 → 같은 집계(사건/km 등)
  async evoBench8(which = 'mean') {
    if (this.evoBenchRun && this.evoBenchRun.running) return;
    if (this.evo.running && !this.evo.paused) this.evo.pause();
    const seed0 = CONFIG.eval.seed, ts0 = this.timeScale, res = [];
    this.evoBenchRun = { which, k: 0, n: 8, running: true, stage: this.evo.stage, gen: this.evo.gen };
    try {
      for (let k = 0; k < 8; k++) {
        CONFIG.eval.seed = 20261124 + k * 7919; this.timeScale = 8; this.paused = false; this.lastBench = null;
        this.startEvoBenchmark(which);
        await this.waitFor(() => this.mode !== 'bench');
        if (!this.lastBench) break;
        res.push(this.lastBench); this.evoBenchRun.k = k + 1;
      }
    } finally { CONFIG.eval.seed = seed0; this.timeScale = ts0; this.evoBenchRun.running = false; }
    const agg = benchAggregate(res);
    this.evoBenchResults = [{ which, stage: this.evoBenchRun.stage, gen: this.evoBenchRun.gen, at: Date.now(), ...agg }, ...(this.evoBenchResults || [])].slice(0, 10);
    this.notify(`BC 동일 벤치마크 (${which === 'mean' ? '평균 θ' : '챔피언'}, 8시드): 사건 ${agg.eventsKm}/km · 차선 이탈 ${agg.laneKm}/km · 도로 이탈 ${agg.offKm}/km (BC 4단계 기준 17.2/km)`, 'ok');
    return agg;
  }
  // BC와 같은 8시드 벤치마크로 자가진화 정책 평가 (같은 지표: 사건/km 등). which = 'mean' | 'champion'
  startEvoBenchmark(which = 'mean') {
    const params = which === 'mean' ? this.evo.theta : this.evo.championParams;
    this._setEvoBrain(params, this.evo.stage);
    this.benchPolicy = { kind: 'evo', which, stage: this.evo.stage, gen: this.evo.gen };
    this.startBenchmark();
  }

  notify(msg, kind = 'info') {
    this.log.unshift({ t: new Date(), msg, kind });
    if (this.log.length > 60) this.log.pop();
    if (this.onNotify) this.onNotify(msg, kind);
  }

  get aiLabel() { return this.aiVersion === 0 ? `v0 (무학습)${this.aiFineTunes ? ' +' + this.aiFineTunes + '피드백' : ''}` : `v${this.aiVersion}${this.aiFineTunes ? ' +' + this.aiFineTunes + '피드백' : ''}`; }

  // ------------------------------------------------------------- 초기화 ----
  async init() {
    await requestPersistence();
    try {
      const es = await db.get('kv', 'evo-state');
      if (es) { this.evo.deserialize(es); this.notify(`자가진화 상태 복원: 세대 ${this.evo.gen}${this.evo.champion ? ` · 챔피언 점수 ${this.evo.champion.score.toFixed(1)}` : ''}`, 'ok'); }
    } catch (e) { this.notify('자가진화 상태 복원 실패: ' + e.message, 'warn'); }
    const st = await db.get('kv', 'lab-state');
    if (st) Object.assign(this.state, st);
    const r1 = await this.aiDS.load();
    const r2 = await this.npcDS.load();
    if (r1.ok) this.notify(`실험용 AI 데이터 ${r1.count}프레임 불러옴`, 'ok');
    else if (r1.reason !== '저장된 데이터 없음') this.notify('AI 데이터 불러오기 실패: ' + r1.reason, 'warn');
    if (r2.ok) this.notify(`NPC 데이터 ${r2.count}샘플 불러옴`, 'ok');
    if (this.state.currentAI) {
      try {
        const m = await loadModelVersion('ai', this.state.currentAI);
        if (!aiModelCompatible(m)) {
          m.dispose();
          this.notify(`저장된 AI 모델 v${this.state.currentAI}은(는) 구형식(센서 스태킹·보조 헤드 이전)이라 사용할 수 없습니다. 새 데이터로 다시 학습하세요.`, 'warn');
          this.state.currentAI = 0; await this.saveState();
        } else {
          this.aiModel.dispose(); this.aiModel = m; this.aiVersion = this.state.currentAI;
          await this._applyModelInputs(this.aiVersion);
          this.notify(`실험용 AI 모델 v${this.aiVersion} 불러옴 (새로고침 후에도 성장 유지)`, 'ok');
        }
      } catch (e) { this.notify('AI 모델 불러오기 실패: ' + e.message, 'warn'); }
    }
    if (this.state.currentNPC) {
      try {
        const m = await loadModelVersion('npc', this.state.currentNPC);
        this.npcModel = m; this.npcVersion = this.state.currentNPC;
        this.npcCtl.setModel(extractMLP(m), this.npcVersion);
        this.notify(`NPC 공통 모델 v${this.npcVersion} 불러옴 → NPC가 학습 모델로 주행`, 'ok');
      } catch (e) { this.notify('NPC 모델 불러오기 실패: ' + e.message, 'warn'); }
    }
  }

  async saveState() {
    try {
      const s = { ...this.state, incidentLog: this.state.incidentLog.slice(0, 100) };
      await db.put('kv', 'lab-state', s);
      return true;
    } catch (e) { this.notify('상태 저장 실패: ' + e.message, 'err'); return false; }
  }

  // ---------------------------------------------------------- 모드 전환 ----
  setMode(mode) {
    if (this.busy && this.busy.startsWith('train') && AI_MODES.has(mode)) {
      this.notify('학습 중에는 AI 주행을 시작할 수 없습니다.', 'warn'); return;
    }
    if (this.mode === 'bench' && mode !== 'bench') this._endBenchmark(true);
    const prev = this.mode;
    this.mode = mode;
    if (mode === 'collect' || prev === 'collect') { this.aiDS.newSegment(); this.npcDS.newSegment(); }
    if (mode === 'collect' && prev !== 'collect') this.dartStats = { total: 0, dart: 0 };
    this.futLabels.reset();
    if (AI_MODES.has(mode) || mode === 'collect' || mode === 'evowatch') {
      this.metrics.reset();
      this.recorder.clear();
      this.respawnEgo(mode === 'collect');
    }
    if (prev === 'evotrack' && mode !== 'evotrack') { this.trackWatch = null; this.view.setTrackScene(null); if (this._cityWorld) { this.world = this._cityWorld; this._cityWorld = null; } this.view.snapCamera && this.view.snapCamera(); }
    if (prev === 'ppowatch' && mode !== 'ppowatch') { this.ppoWatch = null; this.view.setTrackScene(null); if (this._cityWorld) { this.world = this._cityWorld; this._cityWorld = null; } this.view.snapCamera && this.view.snapCamera(); }
    if (prev === 'evolve' && mode !== 'evolve') { if (this.evo.running && !this.evo.paused) this.evo.pause(); this._wakeLock(false); }
    if (mode === 'dagger') this.daggerAdded = 0;
    this.paused = false;
    this.notify(`모드: ${MODE_LABEL[mode]}`);
  }

  respawnEgo(withNoise) {
    const opts = {};
    if (withNoise && rng.next() < CONFIG.data.initialOffsetProb) {
      opts.offset = (rng.next() * 2 - 1) * CONFIG.data.initialOffsetMax;
      opts.headingErr = (rng.next() * 2 - 1) * CONFIG.data.initialHeadingMax;
    }
    if (withNoise && rng.next() < 0.3) opts.speed = 0; // 정지 상태 출발 데이터 확보
    this.world.spawnCar(this.world.ego, opts);
    this.world.dart = null;          // 진행 중이던 DART 외란·복귀 취소
    this.futLabels.reset();          // 연속 구간이 끊김 → 대기 중 미래 레이블은 현재 조향 값(기본) 유지
    this.nav.reset();
    this.latState = newLateralState(); this._hybSteer = null;   // 하이브리드 횡제어 필터 초기화
    this.nav.newTrip(this.world, this.world.ego);
    this.sensors.reset();
    this.aiDS.newSegment();
    this.recorder.clear();
    this.aiOut = new Array(AI_OUT_N).fill(0); this.aiPerc = null;
    this.view.snapCamera && this.view.snapCamera();
  }

  restartWorld(seed) {
    this.world.reset(seed ?? Math.floor(Math.random() * 1e9));
    this.metrics.reset();
    this.respawnEgo(false);
    this.notify('월드 재시작');
  }

  // --------------------------------------------------------- 메인 루프 ----
  frame(realDt) {
    if (this.mode === 'ppowatch') {   // V3 PPO 관전: 헤드리스 환경(DrivingEnv)의 월드를 그대로 3D로 표시
      const W = this.ppoWatch;
      if (W && !this.paused && W.step(realDt, this.timeScale)) this._showPPOWorld();
      for (let i = this.waiters.length - 1; i >= 0; i--) if (this.waiters[i].pred()) { const w = this.waiters.splice(i, 1)[0]; w.res(); }
      return;
    }
    if (this.mode === 'evotrack') {   // 1단계 코스 관전: 메인 시뮬레이션 대신 관전 에피소드 진행
      if (!this.paused) this._stepTrackWatch(realDt);
      for (let i = this.waiters.length - 1; i >= 0; i--) if (this.waiters[i].pred()) { const w = this.waiters.splice(i, 1)[0]; w.res(); }
      return;
    }
    // 진화 중에는 메인 시뮬레이션 정지 (진화 에피소드가 센서 난수열을 독점해야 같은 시드 = 같은 노이즈)
    if (!this.paused && !this.blocking && this.mode !== 'evolve') {
      // 프레임 시간 예산 안에서만 물리 스텝 실행 → 과부하여도 화면/UI가 멈추지 않음.
      // 밀린 시간은 최대 0.25초(시뮬)까지만 이월해 '따라잡기 폭주'를 막는다.
      this.acc = Math.min(this.acc + Math.min(realDt, 0.1) * this.timeScale, 0.25 * Math.max(1, this.timeScale));
      const dt = CONFIG.sim.dt;
      const start = performance.now();
      this._runSteps(start, this.frameBudget || CONFIG.sim.frameBudgetMs);
      // 아직 밀린 시뮬레이션 시간이 있으면 프레임 사이 빈 시간에 짧게 나눠 계속 실행
      if (this.acc >= dt && this.perf && this.perf.behind) this._schedulePump();
    }
    for (let i = this.waiters.length - 1; i >= 0; i--) {
      if (this.waiters[i].pred()) { const w = this.waiters.splice(i, 1)[0]; w.res(); }
    }
  }
  _runSteps(start, budget) {
    const dt = CONFIG.sim.dt;
    while (this.acc >= dt && !this.blocking && !this.paused) {
      const t0 = performance.now();
      this.simStep(dt);
      const t1 = performance.now();
      prof.add('simStep', t1 - t0);
      this.acc -= dt;
      if (t1 - start > budget) break;
    }
  }
  _schedulePump() {
    if (this._pumpQueued) return;
    if (!this._pumpCh) {
      this._pumpCh = new MessageChannel();
      this._pumpCh.port1.onmessage = () => {
        this._pumpQueued = false;
        if (this.paused || this.blocking) return;
        this._runSteps(performance.now(), CONFIG.sim.pumpSliceMs);
        if (this.acc >= CONFIG.sim.dt) this._schedulePump();
      };
    }
    this._pumpQueued = true;
    this._pumpCh.port2.postMessage(0);
  }
  waitFor(pred) { return new Promise((res) => this.waiters.push({ pred, res })); }

  simStep(dt) {
    const world = this.world, ego = world.ego, mode = this.mode;
    this.tick++;
    const sensorTick = this.tick % this.sensorEvery === 0;
    let recordTick = false;
    const isAI = AI_MODES.has(mode);
    if (sensorTick) {
      this.sensorTicks++;
      recordTick = this.sensorTicks % this.recordEvery === 0;
      const ts = performance.now();
      // 카메라는 실제로 쓰일 때만 렌더: AI 주행(매 센서 틱), 데이터 기록 틱, 화면 미리보기(약 15fps)
      const now = performance.now();
      const previewMs = this.busy && this.busy.startsWith('train') ? 250 : CONFIG.ui.cameraPreviewMs; // 학습 중 미리보기 4fps
      const needCam = isAI || mode === 'evowatch' || (recordTick && (mode === 'collect' || mode === 'replay')) || now - this._lastCamPreview > previewMs || !this.lastObs;
      if (needCam && !isAI && !(recordTick && (mode === 'collect' || mode === 'replay'))) this._lastCamPreview = now;
      this.view.sync(world);
      this.lastObs = this.sensors.read(world, ego, this.nav, this.view, dt * this.sensorEvery, this.lastObs && this.lastObs.image, needCam);
      // 내비 차선 계획 (회전 차선 준비·정지 물체 회피·AI 모드 무작위 차선 변경) — 실험용 차량의 Radar만 사용
      const o = this.lastObs;
      this.nav.plan(world, ego, o, isAI && this.settings.aiLaneChanges ? 0.002 : 0);
      // 자가진화 챔피언: 센서 → 신경망 → 제어 (훈련 에피소드와 같은 입력 구성)
      if ((mode === 'evowatch' || (mode === 'bench' && this.benchPolicy)) && this.evoBrain) this._evoCtrl = this._evoAct(o);
      prof.add('sensors', performance.now() - ts);
      // AI 시선 히트맵: 실제 카메라 프레임을 새로 찍은 틱에만, 정해진 주기로 (학습 중에는 생략)
      // AI 주행: 설정 주기 (목표 배속 미달이면 절반). 전문가 주행·수집: 참고용이라 1Hz, 배속 미달이면 생략 (수집 속도 우선)
      const behind = !!(this.perf && this.perf.behind);
      const salHz = isAI ? CONFIG.ui.saliencyHz * (behind ? 0.5 : 1) : behind ? 0 : Math.min(1, CONFIG.ui.saliencyHz);
      if (this.engine !== 'evo' && this.saliency.on && salHz > 0 && needCam && !this.busy && now - this._lastSal > 1000 / salHz) {
        this._lastSal = now;
        const t2 = performance.now();
        this.sal = this.saliencyFor(o.image, o.vec, this.saliency.target, isAI ? this.aiOut : null);
        prof.add('saliency', performance.now() - t2);
      }
    }
    const obs = this.lastObs;

    // ---- 실험용 차량 제어 결정 ----
    if (mode === 'bench' && this.benchPolicy) {
      // 자가진화 정책 벤치마크: 제어 = 신경망 출력만. 전문가 판단은 BC 벤치마크와 같은 정체 판정용으로만 계산
      ego.controls = this._evoCtrl || { steer: 0, throttle: 0, brake: 0 };
      ego.driver = 'evo';
      if (sensorTick) this.label = expertAction(world, ego);
    } else if (mode === 'evowatch') {
      ego.controls = this._evoCtrl || { steer: 0, throttle: 0, brake: 0 };
      ego.driver = 'evo';
      this.label = null;
      // 정체 판정용 (훈련과 동일 기준: 정지했는데 전문가라면 출발했을 상황) — 제어에는 사용하지 않음
      if (sensorTick && ego.v < 0.5) { const a = expertAction(world, ego); this._evoStall = a.throttle > 0.15 ? (this._evoStall || 0) + dt * this.sensorEvery : 0; }
      else if (ego.v >= 0.5) this._evoStall = 0;
    } else if (!isAI) {
      // 전문가가 운전 (expert / collect / replay)
      if (mode !== 'replay') planLaneChange(world, ego, CONFIG.npc.laneChangeProb * 0.6);
      const a = expertAction(world, ego);
      this.label = a;
      if (sensorTick) this.perc = extractPerceptionLabels(world, ego, a.obstacles);
      let steer = a.steer, dr = null;
      if (mode === 'collect') {
        // DART 차선 복귀: 외란(밀어내기) 중에는 기록하지 않고, 복귀 구간만 가중 기록
        if (CONFIG.data.dartRecovery) { dr = dartStep(world, ego, a, dt, this.dartStats); steer += dr.steerAdd; }
        else steer += this._dartNoise(ego.id, dt);
      }
      ego.controls = { steer, throttle: a.throttle, brake: a.brake };
      ego.driver = 'expert';
      this._fillFuture(world.time, a.steer);
      // 정지 대기 중 중복 프레임은 일부만 기록 (데이터 불균형 완화)
      //  정지 유지 중 전문가 제동은 약 0.08이라 예전 조건(제동 > 0.2)은 실제로 걸리지 않았음 → '정지 + 가속 없음'으로 판정
      const idle = ego.v < 0.2 && a.throttle < 0.02 && rng.next() > (mode === 'collect' ? idleKeepProb(this.dartStats) : 0.25);
      if (recordTick && !idle && (mode === 'collect' || mode === 'replay') && obs && (!dr || dr.record)) {
        const src = mode === 'replay' ? SOURCE.REPLAY : SOURCE.EXPERT;
        const w = mode === 'replay' ? 2.0 : dr && dr.weight ? dr.weight : (a.brake > 0.05 ? 1.5 : 1.0);
        const i = this.aiDS.add(obs.image, obs.vec, this._y(a, this.perc), w, src);
        this._queueFuture(i, world.time);
        if (mode === 'collect') { this.dartStats.total++; if (dr && dr.dart) this.dartStats.dart++; }
        if (mode === 'replay') this.replayAdded.push(this.aiDS.count - 1);
      }
    } else {
      // AI가 운전: 오직 신경망 출력만 사용 (전문가 개입 없음)
      if (sensorTick && obs) {
        const tp = performance.now();
        this.aiOut = this.predict(obs);
        this.aiPerc = decodePerception(this.aiOut);
        prof.add('infer', performance.now() - tp);
        // 전문가 정답 레이블 (평가/피드백/DAgger용으로만 계산, 제어에는 사용하지 않음)
        this.label = expertAction(world, ego);
        const L = this.label;
        this.perc = extractPerceptionLabels(world, ego, L.obstacles);
        this._fillFuture(world.time, L.steer);
        if (L.lead) this.metrics.addGap(L.lead.gap);
        this.recorder.push({
          t: world.time, img: obs.image.slice(), vec: obs.vec.slice(),
          ai: this.aiOut.slice(), label: [L.steer, L.throttle, L.brake, ...this.perc], reason: L.reason,
          turning: world.network.isConnector(ego.route.path) || L.reason === 'yield' || L.reason === 'turn',
          targetSpeed: L.targetSpeed, v: ego.v,
          radarNearest: obs.radar.targets[0] ? { dist: obs.radar.targets[0].dist, vr: obs.radar.targets[0].vr } : null,
        });
        if (mode === 'dagger' && recordTick) this._daggerRecord(obs, L);
      }
      // end2end 조향 = 85% 현재 조향 출력 + 15% 0.4초 뒤 예측 조향 (프레임 간 조향 떨림 완화). 신경망 출력만 사용
      const o = this.aiOut, bl = o.length > AI_FUT_IDX ? CONFIG.train.steerBlend : 0;
      const e2e = (1 - bl) * o[0] + bl * (o[AI_FUT_IDX] || 0);
      let steer = e2e;
      // 하이브리드: 신경망 보조 인지 헤드의 차선 오차(o[3])·곡률(o[4]) 추론값 → PD + 곡률 피드포워드 (휠 속도 센서만 추가 사용)
      //  회전 구간(내비 GPS 맵매칭 기준)에서는 end2end 조향으로 부드럽게 전환
      if (CONFIG.control.lateral === 'hybrid' && o.length > 4) {
        if (!this.latState) this.latState = newLateralState();
        if (sensorTick && obs) this._hybSteer = hybridSteer(this.latState, o[3], o[4], obs.imu.speed, world.time);
        const b = turnBlend(this.nav);
        if (this._hybSteer !== null && this._hybSteer !== undefined) steer = (1 - b) * this._hybSteer + b * e2e;
      }
      ego.controls = { steer, throttle: o[1], brake: o[2] };
      ego.driver = 'ai';
      this.recorder.maybeSnapshot(world, this.nav);
    }

    // NPC 데이터 수집: 전문가가 NPC를 운전할 때(공통 모델 비활성) DART 노이즈와 함께 기록
    // (수집 중에는 항상 전문가가 NPC를 운전 → 공통 모델의 시범 데이터)
    if (mode === 'collect') this._collectNPC(dt);

    const tw = performance.now();
    world.step(dt);
    prof.add('world', performance.now() - tw);
    this.metrics.update(ego, dt, world.network);
    if (isAI) this.state.totals.aiDistance += ego.v * dt;
    if (this.nav.update(world, ego)) {
      this.metrics.tripsOk++;
      this.nav.newTrip(world, ego);
    }
    this._handleEgoEvents();
    if (mode === 'replay') {
      this.replayTimer -= dt;
      if (this.replayTimer <= 0) this._endReplay();
    }
    if (mode === 'bench') {
      this.benchTimer -= dt;
      if (this.benchTimer <= 0) this._endBenchmark(false);
    }
    if (mode === 'dagger') this.daggerTime = (this.daggerTime || 0) + dt;
  }

  // 정답 레이블 12차원: [조향, 가속, 제동, 보조 인지 7, 0.4초 뒤 조향, 0.8초 뒤 조향]
  //  미래 조향은 일단 현재 조향으로 채우고, 시간이 흐른 뒤 실제 전문가 조향으로 덮어쓴다 (_fillFuture)
  _y(a, perc) { return [a.steer, a.throttle, a.brake, ...perc, a.steer, a.steer]; }
  _queueFuture(i, t) { this.futLabels.queue(i, t); }
  _fillFuture(now, steer) { this.futLabels.fill(now, steer); }

  _dartNoise(id, dt) {
    let n = this.noise.get(id) || { t: 0, v: 0 };
    if (n.t <= 0 && rng.next() < CONFIG.data.noiseProb * dt) n = { t: CONFIG.data.noiseDuration, v: rng.gauss() * CONFIG.data.noiseSteer };
    n.t -= dt;
    this.noise.set(id, n);
    return n.t > 0 ? n.v : 0;
  }

  _collectNPC(dt) {
    // 월드가 NPC를 전문가로 운전하기 직전, 같은 상태에서 특징/레이블을 기록하고 노이즈를 적용
    const world = this.world;
    if (!this._npcCollector) {
      this._npcCollector = {
        active: true,
        computeAll: (w, npcs, d) => {
          const rec = this.tick % 3 === 0;
          for (const c of npcs) {
            const a = expertAction(w, c);
            c.controls = { steer: a.steer + this._dartNoise(c.id, d), throttle: a.throttle, brake: a.brake };
            c.driver = 'expert';
            if (rec) { this.npcDS.add(null, npcFeatures(w, c), [a.steer, a.throttle, a.brake], a.brake > 0.05 ? 2.5 : 1); this.collectAddedNPC++; }
          }
        },
      };
    }
    world.npcController = this._npcCollector;
    this._restoreNpcCtl = true;
  }

  _daggerRecord(obs, L) {
    if (this.daggerAdded >= CONFIG.dagger.framesPerRound * 4) return;
    const a = this.aiOut;
    const dis = Math.abs(a[0] - L.steer) + Math.abs(a[1] - L.throttle) * 0.5 + Math.abs(a[2] - L.brake);
    if (dis > CONFIG.dagger.disagreeThreshold || rng.next() < CONFIG.dagger.keepRandomProb) {
      const i = this.aiDS.add(obs.image, obs.vec, this._y(L, this.perc), Math.min(3, 1 + 2 * dis), SOURCE.DAGGER);
      this._queueFuture(i, this.world.time);
      this.daggerAdded++;
    }
  }

  _handleEgoEvents() {
    const world = this.world, ego = world.ego;
    if (this.mode === 'evowatch') { this._evoWatchEvents(); return; }
    if (this._restoreNpcCtl) { world.npcController = this.npcCtl; this._restoreNpcCtl = false; }
    let terminal = null, other = null;
    for (const e of world.events) {
      if (e.type === 'hazard') { if (AI_MODES.has(this.mode)) this.metrics.hazards++; continue; }
      if (e.car !== ego) continue;
      if (e.type === 'turnDone') { this.metrics.turnsOk++; continue; }
      if (e.type === 'turnAbort') { this.nav.newTrip(world, ego); continue; }
      if (e.type === 'collision') { terminal = e.kind; other = e.other; }
      else if (e.type === 'centerline' && !terminal) terminal = 'centerline';
      else if (e.type === 'redlight') {
        this.metrics.redLights++;
        if (AI_MODES.has(this.mode)) this._incident('redlight', null, false);
      }
    }
    // 정체 판정 (AI 모드): 전문가라면 출발했을 상황에서 오래 정지
    if (AI_MODES.has(this.mode) && !terminal) {
      const wantsGo = this.label && this.label.throttle > 0.15;
      this._stallT = ego.v < 0.5 && wantsGo ? (this._stallT || 0) + CONFIG.sim.dt : 0;
      if (this._stallT > CONFIG.eval.stallSeconds) { terminal = 'stall'; this._stallT = 0; }
    }
    if (!terminal) return;
    if (this.mode === 'replay') { this._endReplay(); return; }
    if (!AI_MODES.has(this.mode)) { this.respawnEgo(this.mode === 'collect'); return; }
    this.metrics.fail(terminal);
    this._incident(terminal, other, true);
  }

  // 챔피언 관전 중 즉사 이벤트 → 기록 후 리스폰 (훈련과 같은 종료 조건)
  _evoWatchEvents() {
    const world = this.world, ego = world.ego, W = this.evoWatch;
    W.cur = (W.cur || 0) + Math.max(0, ego.v * CONFIG.sim.dt);
    let death = null;
    for (const e of world.events) {
      if (e.car !== ego) continue;
      if (e.type === 'turnDone') this.metrics.turnsOk++;
      else if (e.type === 'turnAbort') this.nav.newTrip(world, ego);
      else if (e.type === 'collision') death = e.kind === 'offroad' || e.kind === 'missedturn' ? 'offroad' : 'collision';
      else if (e.type === 'centerline') death = 'wrongway';
      else if (e.type === 'redlight') { death = 'redlight'; this.metrics.redLights++; }
    }
    if (!death && (this._evoStall || 0) > CONFIG.evo.stallSeconds) death = 'stall';
    if (!death) return;
    W.runs++; W.deaths[death] = (W.deaths[death] || 0) + 1; W.dist += W.cur; W.best = Math.max(W.best, W.cur);
    this.notify(`챔피언 주행 종료: ${{ collision: '충돌', offroad: '도로 이탈', redlight: '신호 위반', wrongway: '역주행·중앙선', stall: '정체' }[death]} · ${W.cur.toFixed(0)}m 주행 → 재출발`, 'warn');
    W.cur = 0; this._evoStall = 0;
    if (death !== 'redlight') this.metrics.fail(death === 'wrongway' ? 'centerline' : death === 'offroad' ? 'offroad' : death === 'stall' ? 'stall' : 'vehicle');
    this.respawnEgo(false);
  }

  // 사고 처리: 피드백 리포트 + (DAgger) 학습 데이터/재연 시범/즉시 교정
  _incident(type, other, terminal) {
    const world = this.world, ego = world.ego;
    let otherInfo = '';
    if (other && other.v !== undefined && other.kind === 'npc') {
      const dx = other.x - ego.x, dz = other.z - ego.z;
      const lx = dx * Math.cos(ego.h) + dz * Math.sin(ego.h);
      otherInfo = lx > 1.5 ? '전방 차량과 충돌' : lx < -1.5 ? '후방 차량이 추돌' : '측면 충돌';
    }
    const hazard = !!(other && (other.broken || other.dart)) || (this.label && this.label.reason === 'hazard');
    const turning = world.network.isConnector(ego.route.path) || (this.label && (this.label.reason === 'yield' || this.label.reason === 'turn'));
    if (other && other.broken) otherInfo = '고장 정차 차량과 충돌';
    if (other && other.dart) otherInfo = '돌발 횡단 보행자와 충돌';
    const inc = this.recorder.build(type, { time: world.time, modelLabel: this.aiLabel, mode: this.mode, speed: ego.v, otherInfo, hazard, turning });
    if (inc.analysis.weakness === 'hazard') this.metrics.hazardFails++;
    const learn = this.mode === 'dagger';
    inc.learned = learn;
    // 사고 직전 프레임 → 전문가 정답 레이블과 함께 학습 데이터로
    // 결정적 순간에 AI가 카메라의 어디를 보고 판단했는지 (Grad-CAM, 약점에 맞는 출력 기준)
    if (inc.frames && inc.frames.length && inc.analysis.critIndex !== undefined) {
      const cf = inc.frames[inc.analysis.critIndex];
      const wk = inc.analysis.weakness;
      const tgt = wk === 'lane' || wk === 'turn' ? 'steer' : wk === 'light' ? 'light' : 'brake';
      if (cf) inc.critCam = this.saliencyFor(cf.img, cf.vec, tgt);
    }
    const added = [];
    if (learn) {
      // 미래 조향 레이블: 기록된 연속 프레임에서 0.4초·0.8초 뒤 전문가 조향 (없으면 현재 값)
      const fr = inc.frames, futAt = (j, dtF) => { for (let k = j + 1; k < fr.length; k++) if (fr[k].t >= fr[j].t + dtF - 1e-6) return fr[k].label[0]; return fr[j].label[0]; };
      for (let j = 0; j < fr.length; j++) {
        const f = fr[j];
        this.aiDS.add(f.img, f.vec, [...f.label.slice(0, AI_FUT_IDX), futAt(j, 0.4), futAt(j, 0.8)], CONFIG.feedback.incidentWeight, SOURCE.INCIDENT);
        added.push(this.aiDS.count - 1);
      }
      inc.framesAdded = added.length;
    }
    delete inc.frames;
    this.incidents.unshift(inc);
    if (this.incidents.length > CONFIG.feedback.maxIncidents) this.incidents.pop();
    this.state.totals.incidents++;
    const wk = inc.analysis.weakness;
    this.state.weakness[wk] = (this.state.weakness[wk] || 0) + 1;
    this.state.incidentLog.unshift({ id: inc.id, at: inc.at, type: inc.typeLabel, model: inc.modelLabel, weakness: wk, advice: inc.analysis.advice[1] || '' });
    if (this.onIncident) this.onIncident(inc);
    if (!terminal) return;

    if (learn && this.settings.replayDemo) {
      const snap = this.recorder.snapshotBefore(world.time, CONFIG.feedback.preCrashSeconds);
      if (snap) { this._startReplay(snap, added); return; }
    }
    if (learn && this.settings.instantFineTune) { this._instantFineTune(added); return; }
    this.respawnEgo(false);
  }

  _startReplay(snap, incidentIdx) {
    this.world.restore(snap.snap);
    // 리스폰된 NPC 객체 참조 갱신
    this.world.npcController = this.npcCtl;
    this.nav.setState(snap.nav);          // 회전 경로·구간 진행 상태까지 복원
    this.sensors.reset();                 // 스태킹 이력은 재연 시점부터 새로 쌓음
    this.latState = newLateralState(); this._hybSteer = null;
    this.replayReturn = this.mode;
    this.replayIncidentIdx = incidentIdx;
    this.replayAdded = [];
    this.replayTimer = CONFIG.feedback.replaySeconds;
    this.aiDS.newSegment();
    this.mode = 'replay';
    this.notify('사고 직전 상황 재연 → 전문가가 올바른 운전을 시범합니다', 'info');
  }
  _endReplay() {
    const ret = this.replayReturn || 'dagger';
    const idx = (this.replayIncidentIdx || []).concat(this.replayAdded || []);
    this.notify(`재연 시범 완료: ${this.replayAdded ? this.replayAdded.length : 0}프레임 추가`, 'ok');
    this.mode = ret;
    this.recorder.clear();
    if (ret === 'dagger' && this.settings.instantFineTune) this._instantFineTune(idx);
    else this.respawnEgo(false);
  }

  async _instantFineTune(focusIdx) {
    if (this.busy || this.aiLegacy) { this.respawnEgo(false); return; }   // 4단계 모델은 현재 데이터 형식으로 미세조정 불가
    if (this.aiDS.count < CONFIG.train.batchSize * 2) { this.respawnEgo(false); return; }
    this.blocking = true;
    this.busy = 'finetune';
    try {
      await train({
        model: this.aiModel, kind: 'ai', dataset: this.aiDS, epochs: 1,
        maxBatches: CONFIG.feedback.fineTuneBatches, focusIdx, focusFrac: 0.4, skipVal: true,
        lr: CONFIG.train.learningRate * 0.5,
        onBatch: (p) => { this.trainProgress = { ...p, kind: 'feedback' }; },
      });
      this.aiFineTunes++;
      this.notify(`전문가 피드백 반영: 즉시 교정 학습 ${CONFIG.feedback.fineTuneBatches}배치 완료 (${this.aiLabel})`, 'ok');
    } catch (e) {
      this.notify('교정 학습 실패: ' + e.message, 'err');
    }
    this.trainProgress = null;
    this.busy = null;
    this.blocking = false;
    this.respawnEgo(false);
  }

  // -------------------------------------------------------- AI 추론 ----
  predict(obs) {
    // model.execute: predict()와 동일한 출력(검증됨), 입력 검사/배치 분할 오버헤드 제거
    return this.predictFast(obs);
  }
  predictLegacy(obs) {
    return tf.tidy(() => {
      const img = tf.tensor4d(Float32Array.from(obs.image.subarray(0, WIDE_SIZE)), [1, IMG_H, IMG_W, 3]).div(255);
      const tele = tf.tensor4d(Float32Array.from(obs.image.subarray(WIDE_SIZE)), [1, TELE_H, TELE_W, 3]).div(255);
      const vec = maskedVec(obs.vec);
      const r = tf.tensor2d(vec.subarray(0, RANGING_IN), [1, RANGING_IN]);
      const s = tf.tensor2d(vec.subarray(RANGING_IN), [1, STATE_IN]);
      const out = this.aiModel.predict(this.aiModel.inputs.length === 3 ? [img, r, s] : [img, r, s, tele]);
      return Array.from(out.dataSync());
    });
  }

  // (실험) 경량 추론 경로: predict()의 입력 검증/배치 분할 오버헤드 없이 그래프 실행
  _inputs(obs) { return this._inputsFrom(obs.image, obs.vec); }
  // 관측 이미지 [광각 | 망원] → 모델 입력 4개 [광각, LiDAR/Radar, 상태, 망원]
  _inputsFrom(image, vec) {
    vec = maskedVec(vec);
    if (!this._imgBuf) { this._imgBuf = new Float32Array(WIDE_SIZE); this._teleBuf = new Float32Array(TELE_SIZE); }
    const f = this._imgBuf, ft = this._teleBuf, k = 1 / 255;
    for (let i = 0; i < f.length; i++) f[i] = image[i] * k;
    for (let i = 0; i < ft.length; i++) ft[i] = image[WIDE_SIZE + i] * k;
    const base = [tf.tensor4d(f, [1, IMG_H, IMG_W, 3]), tf.tensor2d(vec.subarray(0, RANGING_IN), [1, RANGING_IN]), tf.tensor2d(vec.subarray(RANGING_IN), [1, STATE_IN])];
    if (this.aiModel && this.aiModel.inputs.length === 3) return base;   // 망원 입력 없는 모델 (4단계 또는 teleInput=false)
    return [...base, tf.tensor4d(ft, [1, TELE_H, TELE_W, 3])];
  }
  // Grad-CAM 히트맵 (표시용 분석, 제어에 영향 없음)
  saliencyFor(image, vec, target = 'auto', hint = null) {
    try { return tf.tidy(() => this.gradcam.compute(this.aiModel, this._inputsFrom(image, vec), target, hint)); }
    catch (e) { return null; }
  }
  predictFast(obs) {
    return tf.tidy(() => Array.from(this.aiModel.execute(this._inputs(obs), this.aiModel.outputs[0].name).dataSync()));
  }
  async predictAsync(obs) {
    const out = tf.tidy(() => this.aiModel.execute(this._inputs(obs), this.aiModel.outputs[0].name));
    const d = await out.data(); out.dispose();
    return Array.from(d);
  }

  // 예상 주행 경로 (현재 운전자의 제어 출력 기준)
  predictedPath() {
    const ego = this.world.ego;
    return rolloutPath(ego, ego.controls, 3.0, 0.1);
  }

  // ------------------------------------------------------------ 학습 ----
  async trainNPC(epochs = CONFIG.npc.epochs) {
    if (this.busy) { this.notify('다른 작업이 진행 중입니다.', 'warn'); return; }
    if (this.npcDS.count < 500) { this.notify(`NPC 학습 데이터가 부족합니다 (${this.npcDS.count}/500). 먼저 '데이터 수집'을 실행하세요.`, 'warn'); return; }
    this.busy = 'train-npc';
    // 학습 동안 시뮬레이션 일시정지 → GPU를 신경망 연산에만 사용, 끝나면 원래 상태로 복구
    const wasPaused = this.paused;
    this.paused = true;
    const model = createNPCModel();
    const parent = this.npcVersion;
    this.notify(`NPC 공통 모델 학습 시작 (${this.npcDS.count}샘플, ${epochs}에포크)`);
    try {
      const res = await train({
        model, kind: 'npc', dataset: this.npcDS, epochs, batchSize: CONFIG.npc.batchSize, lr: CONFIG.npc.learningRate,
        onBatch: (p) => { this.trainProgress = { ...p, kind: 'npc' }; },
        onEpoch: (r) => { this.state.lossHistory.push({ model: 'npc', version: '(학습중)', ...r }); },
        shouldStop: () => this.stopTraining,
      });
      const last = res.history[res.history.length - 1];
      const entry = await saveModelVersion('npc', model, { samples: this.npcDS.count, epochs: res.history.length, train: last.train, val: last.val, parent });
      for (const h of this.state.lossHistory) if (h.model === 'npc' && h.version === '(학습중)') h.version = entry.version;
      if (this.npcModel) this.npcModel.dispose();
      this.npcModel = model;
      this.npcVersion = entry.version;
      this.state.currentNPC = entry.version;
      this.npcCtl.setModel(extractMLP(model), entry.version);
      await this.npcDS.save();
      await this.saveState();
      this.notify(`NPC 모델 v${entry.version} 학습·저장 완료 → 모든 NPC가 공통 신경망으로 주행 (val ${last.val.toFixed(4)})`, 'ok');
    } catch (e) {
      model.dispose();
      this.notify('NPC 학습 실패: ' + e.message, 'err');
    } finally {
      this.paused = wasPaused;
      this.stopTraining = false;
      this.trainProgress = null;
      this.busy = null;
    }
  }

  // opts.blockedInputs: 처음부터 학습할 때 가릴 입력 (실험용, 기본은 CONFIG.train.blockedInputs)
  async trainAI(epochs = this.settings.epochs, note = '', opts = {}) {
    if (this.busy) { this.notify('다른 작업이 진행 중입니다.', 'warn'); return null; }
    if (this.aiDS.count < 200) { this.notify(`학습 데이터가 부족합니다 (${this.aiDS.count}/200). 먼저 '데이터 수집'을 실행하세요.`, 'warn'); return null; }
    if (AI_MODES.has(this.mode) || this.mode === 'replay') this.setMode('expert');
    this.busy = 'train-ai';
    // 학습 동안 시뮬레이션 일시정지 → GPU를 신경망 연산에만 사용, 끝나면 원래 상태로 복구
    const wasPaused = this.paused;
    this.paused = true;
    // '처음부터' 옵션이면 새 가중치로, 아니면 현재 모델에서 이어서 학습(warm start)
    // 무학습 v0도 처음부터와 같음 → 현재 설정의 차단 입력 적용. 이어서 학습은 그 모델의 설정을 유지.
    if (this.settings.fromScratch || this.aiVersion === 0 || this.aiLegacy) {
      if (this.settings.fromScratch || this.aiLegacy) { this.aiModel.dispose(); this.aiModel = createAIModel(); this.aiLegacy = false; }
      setInputAblation(opts.blockedInputs ?? CONFIG.train.blockedInputs);
    }
    const parent = this.aiVersion;
    const tag = '(학습중)';
    this.notify(`실험용 AI 학습 시작: ${this.aiDS.count}프레임, ${epochs}에포크 (${this.settings.fromScratch ? '처음부터' : '이어서'})`);
    let result = null;
    try {
      const res = await train({
        model: this.aiModel, kind: 'ai', dataset: this.aiDS, epochs,
        onBatch: (p) => { this.trainProgress = { ...p, kind: 'ai' }; },
        onEpoch: (r) => { this.state.lossHistory.push({ model: 'ai', version: tag, ...r }); },
        shouldStop: () => this.stopTraining,
      });
      if (!res.history.length) throw new Error('학습이 중단되었습니다');
      // 저장되는 가중치 = 검증 손실이 가장 낮았던 에포크 (과적합 방지 복원). 기록 지표도 그 에포크 기준
      const last = res.bestEpoch ? res.history[res.bestEpoch - 1] : res.history[res.history.length - 1];
      this.state.round++;
      const entry = await saveModelVersion('ai', this.aiModel, {
        samples: this.aiDS.count, sources: this.aiDS.sourceCounts(), epochs: res.history.length,
        train: last.train, val: last.val, valCtrl: last.valCtrl, lightAcc: last.lightAcc, laneMAE: last.laneMAE,
        parent, round: this.state.round, feedbackTunes: this.aiFineTunes, note, format: AI_MODEL_FORMAT,
        blockedInputs: getInputAblation(), pedalLoss: CONFIG.train.pedalLoss, longitudinal: hasAccelHead(this.aiModel) ? 'accel' : 'pedals',
        bestEpoch: res.bestEpoch, restoredFrom: res.restored, teleInput: this.aiModel.inputs.length === 4,
      });
      for (const h of this.state.lossHistory) if (h.model === 'ai' && h.version === tag) h.version = entry.version;
      this.aiVersion = entry.version; this.aiFineTunes = 0;
      this.state.currentAI = entry.version;
      const ds = await this.aiDS.save();
      await this.saveState();
      this.notify(`AI 모델 v${entry.version} 저장 완료 (train ${last.train.toFixed(4)} / val ${last.val.toFixed(4)}${res.restored ? `, 최적 검증 에포크 ${res.restored}/${res.history.length}로 복원` : ''}), 데이터 ${ds.count}프레임 저장`, 'ok');
      result = entry;
    } catch (e) {
      this.notify('AI 학습 실패: ' + e.message, 'err');
    } finally {
      this.paused = wasPaused;
      this.stopTraining = false;
      this.trainProgress = null;
      this.busy = null;
    }
    return result;
  }

  // ------------------------------------------------------- 벤치마크 ----
  startBenchmark() {
    if (this.busy && this.busy !== 'loop') { this.notify('작업 진행 중에는 평가할 수 없습니다.', 'warn'); return; }
    this.world.reset(CONFIG.eval.seed);
    rng.setState(CONFIG.eval.seed);
    this.tick = 0; this.sensorTicks = 0; this.acc = 0; this._stallT = 0;
    this.npcCtl.timer = 0; this.noise.clear(); this.aiOut = new Array(AI_OUT_N).fill(0); this.aiPerc = null; this.label = null; // 결정론 보장
    this.mode = 'bench';
    this.metrics.reset();
    this.recorder.clear();
    this.sensors.reset();
    this.latState = newLateralState(); this._hybSteer = null;
    this.nav.reset();
    this.nav.newTrip(this.world, this.world.ego);
    this.benchTimer = CONFIG.eval.seconds;
    this._evoPrevR = null; this._evoCtrl = null;
    const bp = this.benchPolicy;
    this.benchModel = bp ? `자가진화 ${bp.which === 'mean' ? '평균 θ' : '챔피언'} (${bp.stage}단계 · 세대 ${bp.gen})` : this.aiLabel;
    this.notify(`벤치마크 평가 시작: 모델 ${this.benchModel}, 고정 시드, ${CONFIG.eval.seconds}초`);
  }
  _endBenchmark(aborted) {
    if (this.mode !== 'bench') return;
    this.mode = 'expert';
    const bp = this.benchPolicy; this.benchPolicy = null;
    if (aborted) { this.notify('벤치마크 중단 (기록 안 함)', 'warn'); this.restartWorld(); return; }
    const s = this.metrics.summary();
    const rec = {
      at: Date.now(), aiVersion: bp ? null : this.aiVersion, model: this.benchModel, npcVersion: this.npcVersion, engine: bp ? 'evo' : 'bc', evo: bp || undefined,
      round: this.state.round, dataset: this.aiDS.count, ...s,
    };
    this.state.evalRecords.push(rec);
    if (s.bestRun > this.state.best.distance) this.state.best = { distance: s.bestRun, version: this.benchModel, at: Date.now() };
    this.saveState();
    this.notify(`평가 완료 [${rec.model}] 무사고 ${s.bestRun.toFixed(0)}m · 충돌 ${s.collisions} · 실패 ${s.failures} · 성공률 ${s.successRate === null ? '-' : (s.successRate * 100).toFixed(0) + '%'}`, 'ok');
    this.lastBench = rec;
    this.restartWorld();
  }

  // ---------------------------------------------- 자동 성장 루프 ----
  async autoLoop(rounds = this.settings.autoRounds) {
    if (this.busy) { this.notify('다른 작업이 진행 중입니다.', 'warn'); return; }
    this.loop = { round: 0, rounds, phase: '준비', cancel: false };
    const cancelled = () => this.loop.cancel;
    try {
      if (this.aiDS.count < Math.min(this.settings.collectTarget, 1500)) {
        this.loop.phase = '전문가 데이터 수집';
        this.setMode('collect');
        const target = this.settings.collectTarget;
        await this.waitFor(() => cancelled() || this.aiDS.count >= target);
      }
      if (cancelled()) throw new Error('cancel');
      if (this.aiVersion === 0) {
        this.loop.phase = '초기 모델 평가';
        this.startBenchmark();
        await this.waitFor(() => cancelled() || this.mode !== 'bench');
        this.loop.phase = '초기 모방학습';
        await this.trainAI(this.settings.epochs, '초기 모방학습');
      }
      for (let r = 1; r <= rounds; r++) {
        if (cancelled()) throw new Error('cancel');
        this.loop.round = r;
        this.loop.phase = `평가 (${r}/${rounds})`;
        this.startBenchmark();
        await this.waitFor(() => cancelled() || this.mode !== 'bench');
        if (cancelled()) throw new Error('cancel');
        this.loop.phase = `DAgger 주행 (${r}/${rounds})`;
        this.setMode('dagger');
        this.daggerTime = 0;
        await this.waitFor(() => cancelled() || (this.daggerTime >= CONFIG.dagger.roundSeconds && this.mode === 'dagger' && !this.blocking));
        if (cancelled()) throw new Error('cancel');
        this.loop.phase = `재학습 (${r}/${rounds})`;
        await this.trainAI(Math.max(2, Math.round(this.settings.epochs / 2)), `DAgger ${r}회차`);
      }
      this.loop.phase = '최종 평가';
      this.startBenchmark();
      await this.waitFor(() => cancelled() || this.mode !== 'bench');
      this.notify('자동 성장 루프 완료', 'ok');
    } catch (e) {
      if (e.message !== 'cancel') this.notify('자동 루프 오류: ' + e.message, 'err');
      else this.notify('자동 성장 루프 중단', 'warn');
      if (this.mode === 'bench') this._endBenchmark(true);
    }
    this.loop = null;
    if (AI_MODES.has(this.mode) || this.mode === 'collect') this.setMode('expert');
  }

  // ---------------------------------------------------- 모델 관리 ----
  async saveAIModelNow() {
    if (this.busy) { this.notify('작업 진행 중', 'warn'); return; }
    try {
      const entry = await saveModelVersion('ai', this.aiModel, {
        samples: this.aiDS.count, sources: this.aiDS.sourceCounts(), parent: this.aiVersion,
        feedbackTunes: this.aiFineTunes, round: this.state.round, note: '수동 저장', format: AI_MODEL_FORMAT,
      });
      this.aiVersion = entry.version; this.aiFineTunes = 0; this.state.currentAI = entry.version;
      const r = await this.aiDS.save();
      await this.npcDS.save();
      const ok = await this.saveState();
      this.notify(`저장 성공: AI 모델 v${entry.version}, 데이터 ${r.count}프레임, 상태 ${ok ? 'OK' : '실패'}`, 'ok');
    } catch (e) { this.notify('저장 실패: ' + e.message, 'err'); }
  }
  async loadAIVersion(v) {
    if (this.busy) { this.notify('작업 진행 중', 'warn'); return; }
    try {
      const m = await loadModelVersion('ai', v);
      const legacy = !aiModelCompatible(m) && aiModelLegacyStage4(m);
      if (!aiModelCompatible(m) && !legacy) { m.dispose(); throw new Error('구형식 모델 (현재 센서 스태킹/보조 헤드 형식과 다름)'); }
      this.aiModel.dispose(); this.aiModel = m; this.aiVersion = v; this.aiFineTunes = 0;
      this.aiLegacy = legacy;   // 4단계 모델(망원 입력 없음): 추론·평가 전용. 학습은 새 모델로 처음부터
      const blocked = await this._applyModelInputs(v);
      this.state.currentAI = v; await this.saveState();
      this.notify(`AI 모델 v${v} 불러오기 성공${blocked.length ? ` (차단 입력: ${blocked.join(', ')})` : ''}`, 'ok');
    } catch (e) { this.notify(`AI 모델 v${v} 불러오기 실패: ${e.message}`, 'err'); }
  }
  async loadNPCVersion(v) {
    try {
      const m = await loadModelVersion('npc', v);
      if (this.npcModel) this.npcModel.dispose();
      this.npcModel = m; this.npcVersion = v; this.state.currentNPC = v;
      this.npcCtl.setModel(extractMLP(m), v);
      await this.saveState();
      this.notify(`NPC 모델 v${v} 불러오기 성공`, 'ok');
    } catch (e) { this.notify(`NPC 모델 v${v} 불러오기 실패: ${e.message}`, 'err'); }
  }
  // 저장된 모델이 학습될 때 가렸던 입력을 그대로 적용 (메타데이터가 없는 이전 모델 = 가림 없음)
  async _applyModelInputs(v) {
    let blocked = [];
    try { const meta = (await listVersions('ai')).find((x) => x.version === v); blocked = (meta && meta.blockedInputs) || []; } catch { /* 기본: 없음 */ }
    setInputAblation(blocked);
    return getInputAblation();
  }
  resetAIModel() {
    if (this.busy) return;
    this.aiModel.dispose(); this.aiModel = createAIModel();
    setInputAblation(CONFIG.train.blockedInputs);
    this.aiVersion = 0; this.aiFineTunes = 0;
    this.state.currentAI = 0; this.saveState();
    this.notify('실험용 AI를 무학습 초기 상태(v0)로 되돌렸습니다 (저장된 버전은 유지)', 'warn');
  }
  setNPCDriver(useModel) {
    if (useModel && !this.npcCtl.mlp) { this.notify('학습된 NPC 모델이 없습니다', 'warn'); return; }
    this.npcCtl.active = useModel;
    this.notify(useModel ? 'NPC: 공통 신경망 운전' : 'NPC: 전문가 운전');
  }
  async deleteVersion(kind, v) {
    if ((kind === 'ai' && v === this.aiVersion) || (kind === 'npc' && v === this.npcVersion)) { this.notify('사용 중인 버전은 삭제할 수 없습니다', 'warn'); return; }
    await deleteModelVersion(kind, v);
    this.notify(`${kind.toUpperCase()} v${v} 삭제됨`, 'ok');
  }
  listVersions(kind) { return listVersions(kind); }
}
