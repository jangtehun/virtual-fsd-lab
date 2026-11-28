// DOM UI: 버튼 연결, 센서 패널, 상태판, 탭(학습/성장 기록/전문가 피드백/저장소/설정/로그)
import { CONFIG } from '../config.js';
import { MODE_LABEL } from '../sim/lab.js';
import { SOURCE_LABEL } from '../ml/dataset.js';
import { WEAKNESS_LABEL } from '../sim/incidents.js';
import { storageEstimate } from '../storage/db.js';
import { IMG_W, IMG_H, WIDE_SIZE, TELE_W, TELE_H } from '../sensors/sensorSuite.js';
import { AI_MODEL_FORMAT, pedalsToAccel, ACCEL_SCALE } from '../ml/models.js';

const REASON_KO = {
  cruise: '순항', curve: '커브 감속', follow: '앞차 추종', 'red light': '신호 정지', pedestrian: '보행자 양보', emergency: '긴급 제동',
  turn: '교차로 회전', yield: '비보호 좌회전 양보', hazard: '돌발 장애물 대응',
};
const LIGHT_KO = ['없음', '적색', '황색', '녹색'];
const LIGHT_CLS = ['', 'red', 'yellow', 'green'];
const cm = (laneNorm) => `${laneNorm >= 0 ? '+' : ''}${(laneNorm * CONFIG.road.laneWidth * 50).toFixed(0)}cm`;   // 반차선 단위 → cm
const ttcTxt = (p) => `${p < 0.05 ? '안전' : p < 0.5 ? '주의' : '위험'} <span class="mini"><i style="width:${(Math.max(0, Math.min(1, p)) * 100).toFixed(0)}%"></i></span>`;
import { drawCamera, drawLidar, drawRadar, drawSpeed, drawWheel, drawLoss, drawGrowth, drawSeries, cameraDataURL, drawSaliency, drawEvo } from './panels.js';
import { brainToJSON, brainFromJSON, paramCount, downsampleCamera, EVO_CAM, EVO_CAM_N } from '../ai/evoBrain.js';
import { DEATH_LABEL } from '../ai/evoTrainer.js';
import { STAGES, MAX_STAGE, stageLabel } from '../ai/scenarios.js';
import { bindPPO, renderPPO } from './ppoPanel.js';

const $ = (id) => document.getElementById(id);
const fmtM = (m) => (m >= 1000 ? (m / 1000).toFixed(2) + ' km' : m.toFixed(0) + ' m');
const ex = (x) => (isFinite(x) ? x.toExponential(2) : '-');
// 아티팩트 뷰어에서는 브라우저 확인 대화상자가 동작하지 않으므로 '한 번 더 눌러 확인' 방식 사용
function armed(btn) {
  if (btn.dataset.armed === '1') { btn.dataset.armed = ''; return true; }
  const orig = btn.textContent;
  btn.dataset.armed = '1'; btn.textContent = '한 번 더 눌러 확인';
  setTimeout(() => { if (btn.dataset.armed === '1') { btn.dataset.armed = ''; btn.textContent = orig; } }, 3000);
  return false;
}

export class UI {
  constructor(lab) {
    this.lab = lab;
    this.ctx = {};
    for (const id of ['camCanvas', 'teleCanvas', 'lidarCanvas', 'radarCanvas', 'speedCanvas', 'wheelCanvas', 'lossCanvas', 'growthCanvas', 'evoCanvas', 'ppoObsCanvas', 'ppoDbgCanvas']) this.ctx[id] = $(id).getContext('2d');
    this.labels = [];
    this.lastSlow = 0;
    this.lastSensor = 0;
    this._bindButtons();
    this._bindTabs();
    this._buildSettings();
    this._bindEvo();
    bindPPO(this);
    if (lab.engine === 'evo') this.showTab('evo');
    if (lab.engine === 'ppo') this.showTab('ppo');
    lab.onNotify = (msg, kind) => this.toast(msg, kind);
    lab.onIncident = () => { this._renderIncidents(); };
  }

  // 메인 3D 뷰포트 ON/OFF (센서 카메라·센서 패널·시뮬레이션은 그대로)
  setViewport(on) {
    const lab = this.lab;
    lab.view.setEnabled(on);
    $('viewToggle').textContent = `3D 뷰포트: ${on ? 'ON' : 'OFF'}`;
    $('viewToggle').classList.toggle('off', !on);
    $('viewOff').classList.toggle('hidden', on);
    $('legend').classList.toggle('hidden', !on);
    if (!on) this.labels.forEach((d) => { d.style.display = 'none'; });
    try { localStorage.setItem('vfsd-viewport', on ? 'on' : 'off'); } catch { /* 무시 */ }
  }

  toast(msg, kind = 'info') {
    const d = document.createElement('div');
    d.className = kind; d.textContent = msg;
    $('toast').prepend(d);
    setTimeout(() => d.remove(), 5000);
    while ($('toast').children.length > 4) $('toast').lastChild.remove();
    this._renderLog();
  }

  _bindButtons() {
    const lab = this.lab;
    const act = {
      expert: () => lab.setMode('expert'),
      collect: () => lab.setMode(lab.mode === 'collect' ? 'expert' : 'collect'),
      trainNPC: () => (lab.busy === 'train-npc' ? (lab.stopTraining = true) : lab.trainNPC()),
      trainAI: () => (lab.busy === 'train-ai' ? (lab.stopTraining = true) : lab.trainAI()),
      auto: () => lab.setMode('auto'),
      dagger: () => lab.setMode('dagger'),
      bench: () => (lab.mode === 'bench' ? lab.setMode('expert') : lab.startBenchmark()),
      loop: () => (lab.loop ? (lab.loop.cancel = true) : lab.autoLoop()),
      pause: () => { lab.paused = !lab.paused; },
      restart: () => lab.restartWorld(),
      save: () => lab.saveAIModelNow(),
      load: () => { this.showTab('storage'); this._renderStorage(); this.toast('저장소 탭에서 불러올 버전을 선택하세요'); },
    };
    document.querySelectorAll('#toolbar button[data-act]').forEach((b) => {
      b.addEventListener('click', () => act[b.dataset.act]());
    });
    $('timeScale').addEventListener('change', (e) => { lab.timeScale = Number(e.target.value); });
    $('camMode').addEventListener('change', (e) => { lab.view.cameraMode = e.target.value; lab.view.snapCamera(); });
    $('viewToggle').addEventListener('click', () => this.setViewport(lab.view.enabled === false));
    $('salOn').checked = lab.saliency.on;
    $('salOn').addEventListener('change', (e) => { lab.saliency.on = e.target.checked; if (!e.target.checked) lab.sal = null; });
    $('salTarget').addEventListener('change', (e) => { lab.saliency.target = e.target.value; lab._lastSal = 0; });
    let saved = null;
    try { saved = localStorage.getItem('vfsd-viewport'); } catch { /* 저장소 사용 불가 */ }
    this.setViewport(saved !== 'off');
  }

  // ------------------------------------------------------ 자가진화 UI ----
  _bindEvo() {
    const lab = this.lab;
    const applyEngine = () => {
      document.body.classList.toggle('engine-evo', lab.engine === 'evo');
      document.body.classList.toggle('engine-bc', lab.engine === 'bc');
      document.body.classList.toggle('engine-ppo', lab.engine === 'ppo');
      $('engineSel').value = lab.engine;
    };
    $('engineSel').addEventListener('change', (e) => {
      lab.setEngine(e.target.value); applyEngine();
      this.showTab(lab.engine === 'evo' ? 'evo' : lab.engine === 'ppo' ? 'ppo' : 'train');
    });
    applyEngine();
    lab.evo.onUpdate = () => { this._evoDirty = true; };
    const act = {
      toggle: () => {
        const E = lab.evo;
        if (E.running && !E.paused && lab.mode === 'evolve') { lab.pauseEvolution(); this.setViewport(this._vpBeforeEvo ?? true); return; }
        this._vpBeforeEvo = lab.view.enabled !== false;
        this.setViewport(false);              // 3D 렌더링 끄고 최고 속도로 진화
        this.showTab('evo');
        lab.startEvolution();
      },
      watch: () => { lab.watchChampion('champion'); this.setViewport(true); },
      save: () => {
        const c = lab.evo.champion;
        const params = lab.evo.championParams;
        const meta = { stage: c ? c.stage : lab.evo.stage, gen: c ? c.gen : lab.evo.gen, score: c ? c.score : null, from: c ? c.from : '평균 θ (챔피언 없음)', savedAt: new Date().toISOString(), generations: lab.evo.gen };
        const blob = new Blob([JSON.stringify(brainToJSON(params, meta))], { type: 'application/json' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob); a.download = `evo-champion-gen${meta.gen}.json`;
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        this.toast(`챔피언 저장: 세대 ${meta.gen} (${(blob.size / 1024).toFixed(0)} KB)`, 'ok');
      },
      load: () => $('evoFile').click(),
    };
    document.querySelectorAll('#toolbar button[data-evo]').forEach((b) => b.addEventListener('click', () => act[b.dataset.evo]()));
    $('evoFile').addEventListener('change', async (e) => {
      const f = e.target.files[0]; e.target.value = '';
      if (!f) return;
      try {
        const obj = JSON.parse(await f.text());
        const params = brainFromJSON(obj);
        lab.loadEvoBrain(params, { gen: obj.gen, score: obj.score ?? -Infinity, stage: obj.stage });
        this.toast(`챔피언 불러옴: ${f.name} (세대 ${obj.gen ?? '?'}) → 관전·진화 출발점으로 사용`, 'ok');
        this._evoDirty = true;
      } catch (err) { this.toast('불러오기 실패: ' + err.message, 'err'); }
    });
  }

  _renderEvo() {
    const lab = this.lab, E = lab.evo, C = CONFIG.evo, S = STAGES[E.stage];
    drawEvo(this.ctx.evoCanvas, E.history);
    const g = E.lastGen, c = E.champion, pr = E.progress;
    const state = E.running ? (E.paused ? '일시정지' : '진화 중') : '정지';
    const sps = E.totalWallSec > 0 ? E.totalSimSec / E.totalWallSec : 0;
    const dl = (d) => Object.entries(d || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${DEATH_LABEL[k] || k} ${v}`).join(' · ');
    const f = (x, d = 1) => (x === null || x === undefined || !isFinite(x) ? '-' : (+x).toFixed(d));
    const W = lab.evoWatch;
    if (!this._evoSetBuilt) {
      this._evoSetBuilt = true;
      $('evoInfo').innerHTML = '<div id="evoStats"></div><div class="evo-set" id="evoActs"></div><div id="evoBench"></div><div class="evo-set" id="evoSet"></div><p class="hint" style="text-align:left">입력은 단계별로 확장됩니다: 1단계 LiDAR·Radar·속도·LiDAR/Radar 변화량 → 2a단계부터 + 회전 명령·카메라 8×8 흑백·신호등 망원 6×6 RGB (총 270). 다음 단계는 이전 단계 모델을 그대로 계승하고, 새 입력의 가중치는 0에서 시작합니다. 운전 규칙 코드는 없습니다.</p>';
      $('evoActs').innerHTML = '<button id="evoTrack" class="primary" title="1단계 공식 챔피언(세대 730)이 처음 보는 1차선 급커브 코스 50개를 차례로 달리는 모습 (학습에 쓰지 않은 코스)">1단계 코스 관전 (챔피언)</button><button id="evoWatchMean" title="평균 θ(기본 주행·계승 모델)로 3D 주행">평균 θ 주행 보기</button><button id="evoBenchMean" title="BC 4단계 기준선과 같은 8시드·90초 벤치마크">BC 동일 벤치마크 (평균 θ)</button><button id="evoBenchChamp">BC 동일 벤치마크 (챔피언)</button><button id="evoStage2" class="accent" title="1단계 공식 챔피언(세대 730, 처음 보는 50시드 이탈 0)을 계승해 2a단계(도시 2차선 · 신호 항상 녹색) 진화 준비">2a단계 시작 (1단계 챔피언 계승)</button><button id="evoPromote" title="졸업 전이라도 다음 단계로 (평균 θ 계승)">다음 단계로 승격</button><label><input type="checkbox" id="evoAuto" checked> 졸업 시 자동 승격</label><label title="개체 24 · 학습 시나리오 1~2 · 검증 시드 4 · 세대 사이 200ms 휴식 (졸업 시험 8 · 게이트 50은 그대로)"><input type="checkbox" id="evoLite"> 모바일 경량 모드 (iPhone 최적화)</label><label>경량 시나리오 <select id="evoLiteScn"><option value="1">1개</option><option value="2">2개</option></select></label>';
      $('evoTrack').addEventListener('click', async () => { try { await lab.startTrackWatch(); this.setViewport(true); this.toast('1단계 챔피언: 처음 보는 급커브 코스 관전 (60초 완주 또는 이탈 시 다음 코스)', 'ok'); } catch (e) { this.toast(e.message, 'err'); } });
      $('evoWatchMean').addEventListener('click', () => { lab.watchChampion('mean'); this.setViewport(true); });
      $('evoBenchMean').addEventListener('click', () => { this.setViewport(true); lab.evoBench8('mean'); });
      $('evoBenchChamp').addEventListener('click', () => { this.setViewport(true); lab.evoBench8('champion'); });
      $('evoPromote').addEventListener('click', (ev) => { if (!armed(ev.target)) return; if (E.running && !E.paused) { this.toast('진화를 일시정지한 뒤 승격하세요', 'warn'); return; } if (!E.promote()) this.toast('마지막 단계입니다', 'warn'); this._evoDirty = true; });
      $('evoStage2').addEventListener('click', async (ev) => { if (!armed(ev.target)) return; try { if (await lab.startStage2FromChampion()) { this.toast('2a단계 준비 완료: [진화 시작]을 누르세요', 'ok'); this._evoDirty = true; } } catch (e) { this.toast(e.message, 'err'); } });
      $('evoAuto').addEventListener('change', (ev) => { E.autoPromote = ev.target.checked; });
      $('evoLite').checked = !!C.mobileLite;
      $('evoLite').addEventListener('change', (ev) => { C.mobileLite = ev.target.checked; lab.notify(`모바일 경량 모드 ${C.mobileLite ? `켜짐: 개체 ${C.lite.population} · 시나리오 ${C.lite.scenarios} · 검증 ${C.lite.valSeeds}` : '꺼짐'} (다음 세대부터)`); this._evoDirty = true; });
      $('evoLiteScn').value = String(C.lite.scenarios);
      $('evoLiteScn').addEventListener('change', (ev) => { C.lite.scenarios = Number(ev.target.value); lab.notify(`경량 모드 학습 시나리오 ${C.lite.scenarios}개 (다음 세대부터)`); this._evoDirty = true; });
      E.onLog = (m) => lab.notify(m, 'ok');
      const fields = [['population', '개체 수 N', 2, 2, 256], ['sigma', '변이 σ', 0.005, 0.001, 1], ['learningRate', '학습률', 0.005, 0.001, 1], ['scenarios', '세대당 시나리오', 1, 1, 8]];
      $('evoSet').innerHTML = fields.map(([k, l, st, mn, mx]) => `<label>${l} <input type="number" data-k="${k}" step="${st}" min="${mn}" max="${mx}" value="${C[k]}"></label>`).join('') + '<label><button id="evoReset" title="평균 θ·챔피언·기록을 모두 지우고 1단계 백지 상태에서 다시 시작">진화 초기화</button></label>';
      $('evoSet').querySelectorAll('input').forEach((inp) => inp.addEventListener('change', () => {
        let v = Number(inp.value); const k = inp.dataset.k;
        if (k === 'population') v = Math.max(2, Math.round(v / 2) * 2);
        if (k === 'scenarios') v = Math.max(1, Math.round(v));
        if (isFinite(v) && v > 0) C[k] = v;
        inp.value = C[k];
      }));
      $('evoReset').addEventListener('click', (ev) => {
        if (!armed(ev.target)) return;
        if (E.running) { this.toast('진화를 정지한 뒤 초기화하세요', 'warn'); return; }
        E.reset(); lab.notify('자가진화 초기화: 1단계 백지 상태'); this._evoDirty = true;
      });
    }
    const vm = g && g.stage === E.stage ? g.vm : null;
    // 현재 학습 채점 엄격도에서의 실제 기준 (검증은 항상 1.0)
    const R = S.relaxedGrade, G0 = S.grade, lv = E.harsh ?? 1, eg = {};
    for (const k of ['departM', 'departSec', 'laneSigma']) eg[k] = R && lv < 1 ? R[k] + (G0[k] - R[k]) * lv : G0[k];
    const rampD = S.rampDist ?? C.harshRampDist;
    const crit = g && g.stage === E.stage ? g.gradCheck : [];
    $('evoStats').innerHTML = `
      <h4>자가진화 엔진 v3 (OpenAI-ES) — <b>${state}</b> · <b>${S.name}</b></h4>
      <table class="evo-kv">
        <tr><td>세대</td><td><b>${E.gen}</b> (이 단계 ${E.stageGen}세대)${pr ? ` · 세대 ${pr.gen} ${pr.phase} ${pr.done}/${pr.total}` : ''}</td></tr>
        <tr><td>학습 엄격도</td><td><b>${(E.harsh ?? 1).toFixed(1)}</b> / 1.0 (이탈 ${f(eg.departM, 2)}m·${f(eg.departSec, 2)}초 · 중앙 σ ${f(eg.laneSigma, 2)}) · 상승 조건: 학습 평균 주행 ≥ ${rampD}m ${C.harshRampStreak}세대 연속 (현재 ${E.rampStreak || 0}세대)<br><span class="hint">검증·졸업 시험은 항상 1.0 (0.75m·0.3초 · σ 0.35)</span></td></tr>
        <tr><td>설정</td><td>${C.mobileLite ? '<b>모바일 경량</b> · ' : ''}개체 ${E.eff.population} (대칭 ${E.eff.population / 2}쌍) · σ ${C.sigma} · 학습률 ${C.learningRate} · 시나리오 ${E.eff.scenarios} · 검증 ${E.eff.valSeeds.length} · 활성 파라미터 ${E.idx.length.toLocaleString()} / ${paramCount().toLocaleString()}</td></tr>
        ${g ? `<tr><td>최근 세대 ${g.gen}</td><td>최고 <b>${f(g.best, 0)}</b> · 평균 ${f(g.mean, 0)} · 학습 평균 주행 ${f(g.dist, 0)}m · ${g.sec}초</td></tr><tr><td>학습 종료 원인</td><td>${dl(g.deaths)}</td></tr>` : ''}
        ${vm && STAGES[E.stage].grade.redRule ? `<tr><td>신호 (검증 ${E.eff.valSeeds.length}시드)</td><td>실패 ${vm.failures ?? '-'}/${E.eff.valSeeds.length} · 신호 위반 ${vm.redRuns} · 적색 정차 거리 ${f(vm.stopDistMean)}m (${vm.stopN ?? 0}회) · 녹색 출발 반응 ${f(vm.reactionMean, 2)}초 (${vm.reactionN ?? 0}회) · 회전 위반 ${vm.turnFails}</td></tr>` : ''}
        ${vm ? `<tr><td>평균 θ 검증 (${E.eff.valSeeds.length}시드)</td><td>주행 <b>${f(vm.dist, 0)}m</b> · 차선 오차 <b>${f(vm.laneErrCm)}cm</b> · 이탈 ${vm.departures} · 조향-차선 상관 ${f(vm.corr, 2)} (곡률 제거 ${f(vm.corrFF, 2)}) · 복귀 최대 ${vm.recoveryMax >= 99 ? '실패' : f(vm.recoveryMax, 1) + '초'}<br><span class="hint">${dl(vm.deaths)}</span></td></tr>` : ''}
        ${crit && crit.length ? `<tr><td>졸업 기준</td><td>${crit.map((i) => `${i.ok ? '✅' : '⬜'} ${i.k} (${i.v === null ? '-' : f(i.v, i.k.includes('주행') ? 0 : 1)})`).join('<br>')}<br><span class="hint">조향-차선 상관 −0.7은 보고만 합니다 (차선 오차 8cm의 전문가도 +0.65 → 졸업 조건에서 제외)</span></td></tr>` : ''}
        <tr><td>챔피언</td><td>${c ? `검증 점수 <b>${f(c.score, 0)}</b> · ${STAGES[c.stage].name.split(' ·')[0]} 세대 ${c.gen} ${c.from}` : '없음'}</td></tr>
        ${E.graduations.length ? `<tr><td>졸업</td><td>${E.graduations.map((x) => `🎓 ${stageLabel(x.stage)}단계 세대 ${x.gen} ${x.who || ''} (${x.gate ? `처음 보는 ${x.gate.n}시드 실패 ${x.gate.failures}` : '시험 8시드'} · 차선 ${f((x.gate || x.test).laneErrCm)}cm · ${f((x.gate || x.test).dist, 0)}m)`).join('<br>')}</td></tr>` : ''}
        <tr><td>누적</td><td>에피소드 ${E.totalEpisodes.toLocaleString()} · 시뮬 ${(E.totalSimSec / 3600).toFixed(2)}시간 · 실제 ${(E.totalWallSec / 60).toFixed(1)}분 · ${sps.toFixed(0)}× 실시간</td></tr>
        ${lab.mode === 'evotrack' && lab.trackWatch ? (() => { const T = lab.trackWatch, done = T.runs, ok = done.filter((r) => r.death === 'timeout').length, ep = T.ep; return `<tr><td>코스 관전</td><td>코스 #${T.course} (처음 보는 코스) · 현재 ${ep ? ep.dist.toFixed(0) : 0}m · ${ep ? ep.world.time.toFixed(0) : 0}/60초<br>지금까지 ${done.length}개 코스: 완주 <b>${ok}</b> · 이탈 ${done.length - ok}${done.length ? ` · 평균 차선 오차 ${f(done.reduce((a, r) => a + (r.laneErr || 0), 0) / done.length * 100)}cm` : ''}</td></tr>`; })() : ''}
        ${lab.mode === 'evowatch' ? `<tr><td>관전 (${W.which === 'mean' ? '평균 θ' : '챔피언'})</td><td>종료 ${W.runs}회 · 현재 ${(W.cur || 0).toFixed(0)}m · 최장 ${W.best.toFixed(0)}m${W.runs ? ' · ' + dl(W.deaths) : ''}</td></tr>` : ''}
      </table>`;
    const br = lab.evoBenchRun, bres = lab.evoBenchResults || [];
    $('evoBench').innerHTML = (br && br.running ? `<p class="hint" style="text-align:left">BC 동일 벤치마크 진행 중: ${br.which === 'mean' ? '평균 θ' : '챔피언'} ${br.k}/8 시드</p>` : '') + (bres.length ? `<h4>BC 동일 벤치마크 (8시드 · 90초)</h4><table class="evo-kv"><tr><td>모델</td><td>사건/km</td><td>차선 이탈/km</td><td>도로 이탈/km</td><td>신호 위반/km</td><td>충돌/km</td><td>차선 오차</td><td>시드당</td></tr><tr><td>BC 4단계 기준</td><td>17.2</td><td>12.31</td><td>0.49</td><td>3.08</td><td>1.38</td><td>101cm</td><td>515m</td></tr>${bres.map((b) => `<tr><td>${b.which === 'mean' ? '평균 θ' : '챔피언'} ${b.stage}단계·세대 ${b.gen}</td><td><b>${b.eventsKm}</b></td><td>${b.laneKm}</td><td>${b.offKm}</td><td>${b.redKm}</td><td>${b.colKm}</td><td>${b.laneErrCm ?? '-'}cm</td><td>${b.mPerRun}m</td></tr>`).join('')}</table>` : '');
    // 진화 중에는 2a 시작(가중치 재설정)·승격 버튼 잠금 (실수로 진행분을 지우지 않도록)
    const lock = E.running && !E.paused;
    for (const id of ['evoStage2', 'evoPromote', 'evoReset']) { const b = $(id); if (b) { b.disabled = lock; b.title = lock ? '진화 중에는 잠김 (일시정지 후 사용)' : b.title.replace('진화 중에는 잠김 (일시정지 후 사용)', ''); if (lock && b.dataset.armed === '1') { b.dataset.armed = ''; } } }
    if (lock && $('evoStage2').textContent !== '2a단계 시작 (1단계 챔피언 계승)') $('evoStage2').textContent = '2a단계 시작 (1단계 챔피언 계승)';
    const tb = document.querySelector('#toolbar button[data-evo="toggle"]');
    const on = E.running && !E.paused && lab.mode === 'evolve';
    tb.textContent = on ? '진화 일시정지' : E.running ? '진화 재개' : E.gen ? '진화 계속' : '진화 시작';
    tb.classList.toggle('active', on);
    document.querySelector('#toolbar button[data-evo="watch"]').classList.toggle('active', lab.mode === 'evowatch');
    $('evoDeaths').textContent = g ? `세대 ${g.gen} 학습 시드 ${g.seeds.join(', ')} · 고정 검증 시드 ${E.eff.valSeeds.length}개 · 단계 1 → 2a → 2b → 3 → 4` : '';
  }

  _bindTabs() {
    document.querySelectorAll('#tabs button').forEach((b) => b.addEventListener('click', () => this.showTab(b.dataset.tab)));
  }
  showTab(name) {
    document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === name));
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('on', t.id === 'tab-' + name));
    this.tab = name;
    if (name === 'storage') this._renderStorage();
    if (name === 'feedback') this._renderIncidents();
    if (name === 'records') this._renderRecords();
    if (name === 'log') this._renderLog();
    if (name === 'evo') this._renderEvo();
    if (name === 'ppo') renderPPO(this);
  }

  _buildSettings() {
    const lab = this.lab, s = lab.settings;
    const f = $('settingsForm');
    f.innerHTML = `
      <div class="form">
        <label>학습 에포크 <input type="number" id="setEpochs" min="1" max="100" value="${s.epochs}"></label>
        <label>수집 목표 (프레임) <input type="number" id="setCollect" min="200" max="${CONFIG.data.datasetMax}" step="100" value="${s.collectTarget}"></label>
        <label>자동 루프 회차 <input type="number" id="setRounds" min="1" max="30" value="${s.autoRounds}"></label>
        <label>사고 시 즉시 교정 학습 <input type="checkbox" id="setFT" ${s.instantFineTune ? 'checked' : ''}></label>
        <label>사고 재연 → 전문가 시범 <input type="checkbox" id="setReplay" ${s.replayDemo ? 'checked' : ''}></label>
        <label>AI 주행 중 차선 변경 명령 <input type="checkbox" id="setLC" ${s.aiLaneChanges ? 'checked' : ''}></label>
        <label>다음 학습은 처음부터 (가중치 초기화) <input type="checkbox" id="setScratch" ${s.fromScratch ? 'checked' : ''}></label>
        <label>교차로 좌·우회전 (내비·NPC) <input type="checkbox" id="setTurns" ${CONFIG.turns.egoTurnProb > 0 ? 'checked' : ''}></label>
        <label>돌발 상황 (고장 차량·돌발 보행자) <input type="checkbox" id="setHazards" ${CONFIG.hazards.enabled ? 'checked' : ''}></label>
        <label>LiDAR 빔 시각화 <input type="checkbox" id="setLidarViz" checked></label>
        <label>횡방향 제어 방식 <select id="setLateral"><option value="hybrid">하이브리드 (AI 인지 → PD 제어기)</option><option value="end2end">end2end (AI 조향 직접)</option></select></label>
        <label>NPC 운전자 <select id="setNPC"><option value="model">학습된 공통 모델</option><option value="expert">전문가</option></select></label>
        <label>실험용 AI 초기화 (v0) <button id="btnResetAI">무학습 상태로</button></label>
      </div>
      <p class="hint" style="text-align:left">고급 설정(센서 수, 해상도, 데이터셋 크기, 학습률 등)은 <code>src/config.js</code>의 CONFIG에서 조정합니다.</p>`;
    const num = (id, key) => $(id).addEventListener('change', (e) => { s[key] = Number(e.target.value); });
    num('setEpochs', 'epochs'); num('setCollect', 'collectTarget'); num('setRounds', 'autoRounds');
    const chk = (id, key) => $(id).addEventListener('change', (e) => { s[key] = e.target.checked; });
    chk('setFT', 'instantFineTune'); chk('setReplay', 'replayDemo'); chk('setLC', 'aiLaneChanges'); chk('setScratch', 'fromScratch');
    const turnDefaults = { ego: CONFIG.turns.egoTurnProb || 0.6, npc: CONFIG.turns.npcTurnProb || 0.4 };
    $('setTurns').addEventListener('change', (e) => {
      CONFIG.turns.egoTurnProb = e.target.checked ? turnDefaults.ego : 0;
      CONFIG.turns.npcTurnProb = e.target.checked ? turnDefaults.npc : 0;
      lab.notify(e.target.checked ? '교차로 회전 켜짐 (다음 경로부터)' : '교차로 회전 꺼짐 (다음 경로부터 직진만)');
    });
    $('setHazards').addEventListener('change', (e) => { CONFIG.hazards.enabled = e.target.checked; lab.notify(e.target.checked ? '돌발 상황 켜짐' : '돌발 상황 꺼짐'); });
    $('setLidarViz').addEventListener('change', (e) => { lab.view.showLidar = e.target.checked; });
    $('setNPC').addEventListener('change', (e) => lab.setNPCDriver(e.target.value === 'model'));
    $('setLateral').value = CONFIG.control.lateral;
    $('setLateral').addEventListener('change', (e) => { CONFIG.control.lateral = e.target.value; lab.latState = null; lab._hybSteer = null; lab.notify(`횡방향 제어: ${e.target.value === 'hybrid' ? '하이브리드' : 'end2end'}`); });
    $('btnResetAI').addEventListener('click', () => lab.resetAIModel());
  }

  // ------------------------------------------------------------- 매 프레임 ----
  update(now) {
    const lab = this.lab, world = lab.world, ego = world.ego, obs = lab.lastObs;
    // 1단계 코스 관전: 도시 주행의 센서 오버레이(레이더 거리 라벨)가 남지 않게 숨김
    const hideLbl = lab.mode === 'evotrack' || lab.mode === 'ppowatch';
    if (hideLbl && !this._trackHid) { this._trackHid = true; this.labels.forEach((d) => { d.style.display = 'none'; }); }
    else if (!hideLbl) this._trackHid = false;
    // PPO 관전: 정책 환경의 실제 센서 (카메라 없음 — 정책은 카메라를 쓰지 않는다)
    if (lab.mode === 'ppowatch' && lab.ppoWatch && now - this.lastSensor > CONFIG.ui.sensorPanelMs) {
      this.lastSensor = now;
      const B = lab.ppoWatch.env.obsB, e = lab.ppoWatch.env;
      if (B.lastLidar) drawLidar(this.ctx.lidarCanvas, B.lastLidar.ranges, e.sensors.lidarAngles, CONFIG.sensors.lidar.maxRange);
      if (B.lastRadar) drawRadar(this.ctx.radarCanvas, B.lastRadar.targets, CONFIG.sensors.radar.range, CONFIG.sensors.radar.fovDeg);
      drawSpeed(this.ctx.speedCanvas, ego.v * 3.6, null);
      drawWheel(this.ctx.wheelCanvas, ego.steerAngle);
      $('thrBar').style.width = ego.controls.throttle * 100 + '%';
      $('brkBar').style.width = ego.controls.brake * 100 + '%';
    }
    // 센서 패널 (약 15fps)
    if (now - this.lastSensor > CONFIG.ui.sensorPanelMs && obs) {
      this.lastSensor = now;
      if (lab.engine === 'evo') {
        // 자가진화 AI가 실제로 받는 입력: 광각 64×64 → 16×16 블록 평균 (큰 화면), 작은 칸 = 원본 광각
        if (!this._evoCam) { this._evoCamF = new Float32Array(EVO_CAM_N); this._evoCam = new Uint8Array(EVO_CAM_N * 3); }
        downsampleCamera(obs.image, this._evoCamF, 0);   // 8×8 흑백 → 미리보기용 RGB
        for (let i = 0; i < EVO_CAM_N; i++) this._evoCam[i * 3] = this._evoCam[i * 3 + 1] = this._evoCam[i * 3 + 2] = this._evoCamF[i] * 255;
        drawCamera(this.ctx.camCanvas, this._evoCam, EVO_CAM, EVO_CAM);
        drawCamera(this.ctx.teleCanvas, obs.image, IMG_W, IMG_H);
      } else {
        drawCamera(this.ctx.camCanvas, obs.image, IMG_W, IMG_H);
        if (obs.image.length > WIDE_SIZE) drawCamera(this.ctx.teleCanvas, obs.image.subarray(WIDE_SIZE), TELE_W, TELE_H);
      }
      const sal = lab.saliency.on ? lab.sal : null;
      if (sal) drawSaliency(this.ctx.camCanvas, sal);
      const si = !lab.saliency.on ? '' : sal ? `AI 시선 근거: ${sal.label}${lab.world.ego.driver === 'ai' ? '' : ' (전문가 주행 중 · 참고용)'}` : 'AI 시선 계산 대기 중…';
      if (si !== this._salTxt) { this._salTxt = si; $('salInfo').textContent = si; }
      drawLidar(this.ctx.lidarCanvas, obs.lidar.ranges, lab.sensors.lidarAngles, CONFIG.sensors.lidar.maxRange);
      drawRadar(this.ctx.radarCanvas, obs.radar.targets, CONFIG.sensors.radar.range, CONFIG.sensors.radar.fovDeg);
      const tgt = lab.label && lab.label.targetSpeed !== undefined && lab.mode !== 'auto' && lab.mode !== 'bench' ? lab.label.targetSpeed * 3.6 : null;
      drawSpeed(this.ctx.speedCanvas, ego.v * 3.6, tgt);
      drawWheel(this.ctx.wheelCanvas, ego.steerAngle);
      $('thrBar').style.width = ego.controls.throttle * 100 + '%';
      $('brkBar').style.width = ego.controls.brake * 100 + '%';
      const isAI = ego.driver === 'ai';
      const L = lab.label;
      // 전문가 정답(레이블) 표시: AI 모드에서는 비교용 흰 눈금 (제어에는 사용되지 않음)
      $('thrLbl').style.display = $('brkLbl').style.display = isAI && L ? 'block' : 'none';
      if (L) { $('thrLbl').style.left = L.throttle * 100 + '%'; $('brkLbl').style.left = L.brake * 100 + '%'; }
      const c = ego.controls;
      $('ctrlTable').innerHTML = `
        <tr><td>운전 주체</td><td>${isAI ? '<span class="tag ai">신경망 ' + lab.aiLabel + '</span>' : ego.driver === 'evo' ? '<span class="tag ai">자가진화 챔피언</span>' : '<span class="tag ex">전문가 정책</span>'}</td></tr>
        <tr><td>조향 / 가속 / 제동</td><td>${c.steer.toFixed(2)} / ${c.throttle.toFixed(2)} / ${c.brake.toFixed(2)}</td></tr>
        ${isAI && L ? `<tr><td>전문가 정답 (레이블만)</td><td>${L.steer.toFixed(2)} / ${L.throttle.toFixed(2)} / ${L.brake.toFixed(2)}</td></tr>` : ''}
        ${L ? `<tr><td>전문가 판단</td><td>${REASON_KO[L.reason] || L.reason}</td></tr>` : ''}
        <tr><td>내비 명령</td><td>${['좌측 차선 변경', '차선 유지', '우측 차선 변경'][lab.nav.command + 1]}${lab.nav.turnCmd ? ` · <b>${lab.nav.turnCmd < 0 ? '좌회전' : '우회전'}</b> ${lab.nav.toTurn !== null ? fmtM(Math.max(0, lab.nav.toTurn)) + ' 앞' : '진행 중'}` : ''} · 목적지 ${fmtM(Math.max(0, obs.route.destDist))}</td></tr>
        ${ego.blinker ? `<tr><td>방향지시등</td><td>${['좌측', '', '우측', '비상등'][ego.blinker + 1]}</td></tr>` : ''}`;
      $('imuTable').innerHTML = `
        <tr><td>GPS (노이즈)</td><td>${obs.gps.x.toFixed(1)}, ${obs.gps.z.toFixed(1)}</td><td>요레이트</td><td>${obs.imu.yawRate.toFixed(2)} rad/s</td></tr>
        <tr><td>종가속도</td><td>${obs.imu.accel.toFixed(2)} m/s²</td><td>횡가속도</td><td>${obs.imu.latAccel.toFixed(2)} m/s²</td></tr>
        <tr><td>헤딩</td><td>${((obs.imu.heading * 180) / Math.PI).toFixed(0)}°</td><td>경유점 방위</td><td>${((obs.route.b1 * 180) / Math.PI).toFixed(0)}° / ${((obs.route.b2 * 180) / Math.PI).toFixed(0)}°</td></tr>`;
      this._renderPerception(isAI);
      $('camInfo').textContent = lab.engine === 'evo' ? `자가진화 AI 입력 ${EVO_CAM}×${EVO_CAM} 흑백 (광각 ${IMG_W}×${IMG_H} 블록 평균) + 망원 신호 6×6 RGB @ ${CONFIG.sensors.sensorHz}Hz` : `광각 ${IMG_W}×${IMG_H} + 망원 ${TELE_W}×${TELE_H} @ ${CONFIG.sensors.sensorHz}Hz`;
      const tl = document.querySelector('.telebox small'); if (tl) tl.textContent = lab.engine === 'evo' ? `원본 광각 ${IMG_W}×${IMG_H}` : `망원 ${TELE_W}×${TELE_H}`;
      if (lab.view.enabled !== false) this._radarLabels(obs);
    }
    if (lab.view.enabled === false && now - (this._lastOff || 0) > 250) {
      this._lastOff = now;
      const E = lab.evo, pr = E.progress;
      if (lab.mode === 'evolve') $('viewOffStats').textContent = `자가진화 ${E.paused ? '일시정지' : '진행 중'} · 세대 ${E.gen}${pr ? ` · ${pr.phase} ${pr.done}/${pr.total}` : ''} · 누적 에피소드 ${E.totalEpisodes.toLocaleString()} · 평균 ${(E.totalWallSec ? E.totalSimSec / E.totalWallSec : 0).toFixed(1)}× 실시간`;
      else $('viewOffStats').textContent = `${MODE_LABEL[lab.mode]}${lab.paused ? ' (일시정지)' : ''} · 배속 ${lab.timeScale}× (실제 ${lab.perf ? lab.perf.speed.toFixed(1) : '-'}×) · 수집 ${lab.aiDS.count.toLocaleString()}프레임 / NPC ${lab.npcDS.count.toLocaleString()}`;
    }
    // HUD (배지·버튼 상태는 hudMs 간격으로만 갱신 → DOM 작업 절약)
    if (now - (this._lastHud || 0) < CONFIG.ui.hudMs) return;
    this._lastHud = now;
    $('modeBadge').textContent = MODE_LABEL[lab.mode] + (lab.paused ? ' (일시정지)' : '') + (lab.timeScale > 1 ? ` · ${lab.timeScale}×` : '');
    $('recBadge').classList.toggle('hidden', !(lab.mode === 'collect' || lab.mode === 'dagger' || lab.mode === 'replay'));
    $('recBadge').textContent = lab.mode === 'collect' ? '● REC 전문가 데이터' : lab.mode === 'dagger' ? `● REC DAgger 교정 ${lab.daggerAdded}` : lab.mode === 'replay' ? '● REC 재연 시범' : '';
    const db = $('driverBadge');
    db.className = ego.driver === 'ai' || ego.driver === 'evo' ? 'ai' : 'expert';
    db.textContent = lab.mode === 'ppowatch' && lab.ppoWatch ? `조종: ${lab.ppoWatch.model.label} (물리 센서 · μ)` : lab.mode === 'evotrack' ? '조종: 1단계 챔피언 (세대 730)' : ego.driver === 'ai' ? `조종: 신경망 ${lab.aiLabel}` : ego.driver === 'evo' ? `조종: 자가진화 챔피언 (세대 ${lab.evo.champion ? lab.evo.champion.gen : '-'})` : '조종: 전문가';
    const busy = lab.busy || (lab.loop ? 'loop' : null);
    $('busyBadge').classList.toggle('hidden', !busy && !lab.loop);
    $('busyBadge').textContent = lab.loop ? `자동 성장 루프 · ${lab.loop.phase}` : lab.busy === 'finetune' ? '전문가 피드백 반영 학습 중…' : lab.busy === 'train-ai' ? 'AI 학습 중 (시뮬레이션 일시정지)' : lab.busy === 'train-npc' ? 'NPC 학습 중 (시뮬레이션 일시정지)' : '';

    if (lab.perf) {
      const g = lab.perf;
      $('perfBadge').textContent = `실제 ${g.speed.toFixed(1)}× / 목표 ${lab.timeScale}× · ${g.fps.toFixed(0)} FPS · 해상도 ${(g.scale * 100).toFixed(0)}%`;
      $('perfBadge').style.color = g.behind ? 'var(--amber)' : 'var(--dim)';
    }
    if (now - this.lastSlow > CONFIG.ui.slowMs) { this.lastSlow = now; this._slowUpdate(); }
  }

  // AI 내부 인식: 멀티태스크 보조 헤드 추론값 vs 같은 순간의 정답 (정답은 표시·평가용, AI 입력 아님)
  _renderPerception(isAI) {
    const lab = this.lab, P = lab.aiPerc, T = lab.perc;
    if (!T) { $('percTable').innerHTML = ''; return; }
    const tl = T.slice(3).indexOf(1);
    const truth = {
      light: `<span class="lamp ${LIGHT_CLS[tl]}"></span>${LIGHT_KO[tl]}`, lane: cm(T[0] * 1.5), curv: T[1], ttc: T[2],
    };
    const curvTxt = (c) => `${Math.abs(c) < 0.05 ? '직선' : c > 0 ? '우' : '좌'} ${Math.abs(c).toFixed(2)}`;
    if (!isAI || !P) {
      $('percTable').innerHTML = `<tr><th></th><th>AI 추론</th><th>정답</th></tr>
        <tr><td>전방 신호등</td><td>-</td><td>${truth.light}</td></tr>
        <tr><td>차선 오차</td><td>-</td><td>${truth.lane}</td></tr>
        <tr><td>전방 곡률</td><td>-</td><td>${curvTxt(truth.curv)}</td></tr>
        <tr><td>충돌 위험(TTC)</td><td>-</td><td>${ttcTxt(truth.ttc)}</td></tr>${this._mapRow()}
        <tr><td colspan="3"><small>AI 추론은 AI 주행(자율주행·DAgger·평가) 중에 표시됩니다</small></td></tr>`;
      return;
    }
    const ok = P.lightClass === tl;
    $('percTable').innerHTML = `<tr><th></th><th>AI 추론</th><th>정답</th></tr>
      <tr><td>전방 신호등</td><td><span class="lamp ${LIGHT_CLS[P.lightClass]}"></span>${LIGHT_KO[P.lightClass]} ${(P.lightConf * 100).toFixed(0)}%${ok ? '' : ' <span style="color:var(--red)">✕</span>'}</td><td>${truth.light}</td></tr>
      <tr><td>차선 오차</td><td>${cm(P.lane)}</td><td>${truth.lane}</td></tr>
      <tr><td>전방 곡률</td><td>${curvTxt(P.curv)}</td><td>${curvTxt(truth.curv)}</td></tr>
      <tr><td>충돌 위험(TTC)</td><td>${ttcTxt(P.ttc)}</td><td>${ttcTxt(truth.ttc)}</td></tr>${this._targetSpeedRow()}`;
  }
  // 지도 전방 정보 (AI 입력과 같은 값: 지도 + 노이즈 GPS 맵매칭; 신호 색은 포함하지 않음)
  _mapRow() {
    const lab = this.lab, hz = lab.nav.mapHorizon ? lab.nav.mapHorizon(lab.world) : null;
    if (!hz) return '';
    const cv = hz.curveV * 3.6;
    return `<tr><td>지도 전방 (입력)</td><td colspan="2">정지선 ${hz.stopDist < 60 ? hz.stopDist.toFixed(0) + 'm' : '60m+'} · 커브 권장 ${cv > 150 ? '-' : cv.toFixed(0) + ' km/h'}</td></tr>`;
  }
  // 종방향 판단: 원하는 가속도 → "1초 뒤 목표 속도" (AI 출력 vs 같은 순간 전문가 판단)
  _targetSpeedRow() {
    const lab = this.lab, v = lab.world.ego.v, o = lab.aiOut, e = lab.label;
    const mapRow = this._mapRow();
    if (!o) return mapRow;
    const tgt = (thr, brk) => Math.max(0, v + pedalsToAccel(thr, brk, v) * ACCEL_SCALE * 1.0) * 3.6;
    const ai = tgt(o[1], o[2]), ex = e ? tgt(e.throttle, e.brake) : null;
    const bad = ex !== null && Math.abs(ai - ex) > 8;
    return `<tr><td>1초 뒤 목표 속도</td><td>${ai.toFixed(0)} km/h${bad ? ' <span style="color:var(--red)">✕</span>' : ''}</td><td>${ex === null ? '-' : ex.toFixed(0) + ' km/h'}</td></tr>`
      + mapRow;
  }

  _radarLabels(obs) {
    const lab = this.lab, ego = lab.world.ego, ov = $('overlay');
    const tg = obs.radar.targets;
    while (this.labels.length < tg.length) { const d = document.createElement('div'); d.className = 'rlabel'; ov.appendChild(d); this.labels.push(d); }
    this.labels.forEach((d, i) => {
      const t = tg[i];
      if (!t) { d.style.display = 'none'; return; }
      // Radar 측정값(거리/방위)으로부터 위치를 복원해 라벨 표시 (실측 기반)
      const a = ego.h + t.bearing;
      const p = lab.view.toScreen(ego.x + Math.cos(a) * t.dist, 2.2, ego.z + Math.sin(a) * t.dist);
      if (!p) { d.style.display = 'none'; return; }
      d.style.display = 'block';
      d.style.left = p.x + 'px'; d.style.top = p.y + 'px';
      d.textContent = `${t.dist.toFixed(1)}m ${t.vr >= 0 ? '+' : ''}${t.vr.toFixed(1)}m/s`;
    });
  }

  _slowUpdate() {
    const lab = this.lab, m = lab.metrics, s = lab.state;
    $('sMode').textContent = MODE_LABEL[lab.mode];
    $('sFrames').textContent = `${lab.aiDS.count.toLocaleString()} / NPC ${lab.npcDS.count.toLocaleString()}`;
    const lastAI = [...s.lossHistory].reverse().find((h) => h.model === 'ai');
    const p = lab.trainProgress;
    $('sEpoch').textContent = p ? `${p.epoch}/${p.epochs} (${p.kind})` : lastAI ? `${lastAI.epoch} (v${lastAI.version})` : '-';
    $('sTrain').textContent = p ? ex(p.loss) : lastAI ? ex(lastAI.train) : '-';
    $('sVal').textContent = lastAI ? ex(lastAI.val) : '-';
    $('sColl').textContent = `${m.collisions + m.pedHits} / ${m.tripsFail}`;
    $('sRun').textContent = fmtM(m.runDist);
    $('sBest').textContent = fmtM(Math.max(s.best.distance, m.bestRun));
    $('sModel').textContent = lab.aiLabel;
    if (lab.engine === 'evo') {
      // 자가진화 엔진: 손실·데이터 대신 세대·적합도 표시 (라벨도 교체)
      this._evoLabels = true;
      const E = lab.evo, g = E.lastGen, lb = (id, t) => { const el = $(id).previousElementSibling; if (el && el.textContent !== t) el.textContent = t; };
      lb('sFrames', '누적 에피소드'); lb('sEpoch', '세대'); lb('sTrain', '세대 최고 Best'); lb('sVal', '세대 평균 Mean'); lb('sModel', '챔피언');
      $('sFrames').textContent = E.totalEpisodes.toLocaleString();
      $('sEpoch').textContent = String(E.gen);
      $('sTrain').textContent = g ? g.best.toFixed(1) : '-';
      $('sVal').textContent = g ? g.mean.toFixed(1) : '-';
      $('sModel').textContent = E.champion ? `세대 ${E.champion.gen} · ${E.champion.score.toFixed(0)}점` : '없음';
    } else if (this._evoLabels !== false) {
      this._evoLabels = false;
      [['sFrames', '수집 프레임'], ['sEpoch', '학습 에포크'], ['sTrain', 'Train Loss'], ['sVal', 'Val Loss'], ['sModel', 'AI 모델']].forEach(([id, t]) => { $(id).previousElementSibling.textContent = t; });
    }
    $('sNPC').textContent = lab.npcCtl.active ? `v${lab.npcVersion} 신경망` : '전문가';
    let prog = 0, lbl = '';
    if (p) { prog = ((p.epoch - 1) * p.batches + p.batch) / (p.epochs * p.batches); lbl = `${p.kind === 'npc' ? 'NPC' : p.kind === 'feedback' ? '피드백 교정' : 'AI'} 학습 ${(prog * 100).toFixed(0)}% · 배치 ${p.batch}/${p.batches}`; }
    else if (lab.mode === 'collect') { prog = lab.aiDS.count / lab.settings.collectTarget; lbl = `수집 ${lab.aiDS.count}/${lab.settings.collectTarget}`; }
    else if (lab.mode === 'bench') { prog = 1 - lab.benchTimer / CONFIG.eval.seconds; lbl = `평가 ${(prog * 100).toFixed(0)}%`; }
    else if (lab.mode === 'dagger') { prog = Math.min(1, lab.daggerAdded / CONFIG.dagger.framesPerRound); lbl = `DAgger 교정 데이터 ${lab.daggerAdded}/${CONFIG.dagger.framesPerRound}`; }
    else if (lab.mode === 'replay') { prog = 1 - lab.replayTimer / CONFIG.feedback.replaySeconds; lbl = '사고 재연 시범'; }
    if (lab.mode === 'evolve' && lab.evo.progress) { const q = lab.evo.progress; prog = q.done / q.total; lbl = `세대 ${q.gen} ${q.phase} ${q.done}/${q.total}`; }
    $('sProg').style.width = Math.min(100, prog * 100) + '%';
    $('sProgLbl').textContent = lbl;

    // 버튼 상태
    const set = (act, on, text) => { const b = document.querySelector(`#toolbar button[data-act="${act}"]`); b.classList.toggle('active', on); if (text) b.textContent = text; };
    set('expert', lab.mode === 'expert'); set('collect', lab.mode === 'collect', lab.mode === 'collect' ? '수집 중지' : '데이터 수집');
    set('auto', lab.mode === 'auto'); set('dagger', lab.mode === 'dagger' || lab.mode === 'replay');
    set('bench', lab.mode === 'bench', lab.mode === 'bench' ? '평가 중단' : '벤치마크 평가');
    set('loop', !!lab.loop, lab.loop ? '루프 중지' : '자동 성장 루프');
    set('trainAI', lab.busy === 'train-ai', lab.busy === 'train-ai' ? '학습 중지' : '실험용 AI 학습');
    set('trainNPC', lab.busy === 'train-npc', lab.busy === 'train-npc' ? '학습 중지' : 'NPC 학습');
    set('pause', lab.paused, lab.paused ? '재개' : '일시정지');
    $('setNPC').value = lab.npcCtl.active ? 'model' : 'expert';

    if (this.tab === 'ppo') { this._ppoDirty = false; renderPPO(this); }
    if (this.tab === 'evo' || this._evoDirty) { this._evoDirty = false; if (this.tab === 'evo') this._renderEvo(); }
    if (this.tab === undefined || this.tab === 'train') this._renderTrain();
    if (this.tab === 'records') this._renderRecords();
  }

  _renderTrain() {
    const lab = this.lab;
    drawLoss(this.ctx.lossCanvas, lab.state.lossHistory, lab.trainProgress && lab.trainProgress.loss);
    const src = lab.aiDS.sourceCounts();
    const split = lab.aiDS.count ? lab._splitCache && lab._splitCache.v === lab.aiDS.version ? lab._splitCache : (lab._splitCache = { v: lab.aiDS.version, ...countSplit(lab.aiDS) }) : { train: 0, val: 0 };
    const p = lab.trainProgress;
    $('trainInfo').innerHTML = `
      <h4>실험용 AI 데이터셋</h4>
      <div class="big">${lab.aiDS.count.toLocaleString()} <small>/ ${CONFIG.data.datasetMax.toLocaleString()} 프레임 (${(lab.aiDS.bytes() / 1e6).toFixed(0)} MB)</small></div>
      <div>Train ${split.train.toLocaleString()} · Validation ${split.val.toLocaleString()}</div>
      <div>${src.map((n, i) => `${SOURCE_LABEL[i]} <b>${n}</b>`).join(' · ')}</div>
      <h4 style="margin-top:8px">모델</h4>
      <div>실험용 AI: <b>${lab.aiLabel}</b> · 파라미터 ${lab.aiModel.countParams().toLocaleString()} · 학습 회차 ${lab.state.round}</div>
      ${lastAux(lab) ? `<div>보조 인지 헤드 (검증): 신호 인식 정확도 <b>${(lastAux(lab).lightAcc * 100).toFixed(0)}%</b> · 차선 오차 MAE <b>${(lastAux(lab).laneMAE * 100).toFixed(0)}cm</b> · TTC MAE ${lastAux(lab).ttcMAE.toFixed(2)} · 제어 손실 ${ex(lastAux(lab).valCtrl)}</div>` : ''}
      <div>NPC 공통 모델: <b>${lab.npcVersion ? 'v' + lab.npcVersion : '없음'}</b> ${lab.npcCtl.active ? '(NPC 주행 중, 배치 추론 ' + lab.npcCtl.lastBatchMs.toFixed(2) + 'ms)' : '(전문가가 NPC 운전)'}</div>
      ${p ? `<div style="margin-top:6px">진행: ${p.kind} 에포크 ${p.epoch}/${p.epochs}, 배치 ${p.batch}/${p.batches}, 손실 ${ex(p.loss)}</div>` : ''}`;
  }

  _renderRecords() {
    const lab = this.lab, recs = lab.state.evalRecords;
    drawGrowth(this.ctx.growthCanvas, recs);
    const rows = recs.slice().reverse().map((r) => `<tr>
      <td>${r.model}</td><td>${r.round ?? '-'}</td><td>${r.dataset ?? '-'}</td><td>${r.bestRun.toFixed(0)} m</td><td>${r.distance.toFixed(0)} m</td>
      <td class="${r.collisions ? 'bad' : 'good'}">${r.collisions}</td><td>${r.offroads}</td><td>${r.laneDepartures}</td><td>${r.redLights}</td>
      <td>${r.successRate === null ? '-' : (r.successRate * 100).toFixed(0) + '%'} <small>(${r.tripsOk}/${r.tripsOk + r.tripsFail})</small></td>
      <td>${r.avgGap === null ? '-' : r.avgGap.toFixed(1) + 'm'}</td><td>${(r.laneKeep * 100).toFixed(0)}%</td><td>${(r.avgSpeed * 3.6).toFixed(0)}</td>
      <td>${r.hardBrakes}/${r.hardSteers}</td><td>${r.turnsOk ?? '-'} / ${r.missedTurns ?? '-'}</td><td>${r.hazards === undefined ? '-' : `${r.hazardFails}/${r.hazards}`}</td><td>${r.npcVersion ? 'v' + r.npcVersion : '전문가'}</td></tr>`).join('');
    $('recordTable').innerHTML = recs.length ? `<table class="rec"><tr><th>모델</th><th>회차</th><th>데이터</th><th>최장 무사고</th><th>총 거리</th><th>충돌</th><th>도로이탈</th><th>차선이탈</th><th>신호위반</th><th>성공률</th><th>평균 차간</th><th>차선유지율</th><th>평균 km/h</th><th>급제동/급조향</th><th>회전 성공/이탈</th><th>돌발 실패/발생</th><th>NPC</th></tr>${rows}</table>` : '<p>아직 평가 기록이 없습니다. "벤치마크 평가"는 고정 시드 교통 상황에서 현재 모델을 측정합니다.</p>';
    const s = lab.metrics.summary();
    $('liveMetrics').innerHTML = `<small>현재 세션(${MODE_LABEL[lab.mode]}): 거리 ${fmtM(s.distance)} · 충돌 ${s.collisions} · 이탈 ${s.offroads} · 차선이탈 ${s.laneDepartures} · 신호위반 ${s.redLights} · 회전 ${s.turnsOk}/이탈 ${s.missedTurns} · 돌발 실패 ${s.hazardFails}/${s.hazards} · 성공 ${s.tripsOk}/${s.tripsOk + s.tripsFail} · 차선유지 ${(s.laneKeep * 100).toFixed(0)}% · 최고 기록 ${fmtM(lab.state.best.distance)} (${lab.state.best.version || '-'})</small>`;
  }

  _renderIncidents() {
    const lab = this.lab;
    const wk = lab.state.weakness;
    const total = Object.values(wk).reduce((a, b) => a + b, 0);
    $('weakness').innerHTML = `<div class="weak"><b>약점 분석 (누적 ${total}건, 전문가 피드백 기준):</b> ${Object.entries(wk).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<span>${WEAKNESS_LABEL[k] || k} ${v}</span>`).join('') || '<span>아직 사고 없음</span>'}</div>`;
    const list = $('incidentList');
    list.innerHTML = '';
    for (const inc of lab.incidents) {
      const d = document.createElement('div');
      d.className = 'inc';
      const img = inc.critImage ? `<figure class="incimg"><img src="${inc._url || (inc._url = cameraDataURL(inc.critImage, IMG_W, IMG_H, inc.critCam))}" title="결정적 순간의 AI 카메라 입력${inc.critCam ? ' + AI 시선 히트맵' : ''}">${inc.critCam ? `<figcaption>AI 시선: ${inc.critCam.label}</figcaption>` : ''}</figure>` : '<div></div>';
      d.innerHTML = `${img}<div><h5>#${inc.id} ${inc.typeLabel} ${inc.otherInfo ? '· ' + inc.otherInfo : ''}</h5>
        <div class="meta">${new Date(inc.at).toLocaleTimeString()} · 모델 ${inc.modelLabel} · ${MODE_LABEL[inc.mode]} · ${(inc.speed * 3.6).toFixed(0)} km/h
        ${inc.learned ? ` · 학습 반영: 사고 직전 ${inc.framesAdded}프레임(가중치 ${CONFIG.feedback.incidentWeight})` : ' · (평가/자율주행 모드: 기록만)'}</div>
        <ul>${inc.analysis.advice.map((a) => `<li>${a}</li>`).join('')}</ul></div>
        <canvas width="260" height="90"></canvas>`;
      list.appendChild(d);
      drawSeries(d.querySelector('canvas').getContext('2d'), inc.analysis.series);
    }
    if (!lab.incidents.length) list.innerHTML = '<p>AI 주행(자율주행/DAgger/평가) 중 사고·위반이 발생하면 전문가가 직전 4초를 분석한 피드백 리포트가 여기에 표시됩니다.</p>';
  }

  async _renderStorage() {
    const lab = this.lab;
    const est = await storageEstimate();
    $('storageInfo').innerHTML = `
      <h4>브라우저 저장 공간 (IndexedDB)</h4>
      <div class="big">${(est.usage / 1e6).toFixed(1)} MB <small>/ ${(est.quota / 1e9).toFixed(1)} GB</small></div>
      <div>AI 데이터 ${lab.aiDS.count}프레임 (메모리 ${(lab.aiDS.bytes() / 1e6).toFixed(0)}MB) · NPC 데이터 ${lab.npcDS.count}샘플</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px">
        <button id="stSave">데이터 지금 저장</button>
        <button id="stTrim">AI 데이터 절반으로 줄이기</button>
        <button id="stClearAI">AI 데이터 삭제</button>
        <button id="stClearNPC">NPC 데이터 삭제</button>
        <button id="stPrune">오래된 모델 정리 (최근 5개 유지)</button>
        <button id="stClearRec">평가 기록 초기화</button>
      </div>`;
    $('stSave').onclick = async () => {
      try { const a = await lab.aiDS.save(); const b = await lab.npcDS.save(); await lab.saveState(); this.toast(`저장 성공: AI ${a.count}프레임, NPC ${b.count}샘플`, 'ok'); } catch (e) { this.toast('저장 실패: ' + e.message, 'err'); }
      this._renderStorage();
    };
    $('stTrim').onclick = async () => { lab.aiDS.trimTo(Math.floor(lab.aiDS.count / 2)); await lab.aiDS.save(true); this.toast(`AI 데이터 ${lab.aiDS.count}프레임으로 축소·저장`, 'ok'); this._renderStorage(); };
    $('stClearAI').onclick = async (e) => { if (!armed(e.currentTarget)) return; lab.aiDS.clear(); await lab.aiDS.wipeStorage(); this.toast('AI 데이터 삭제됨', 'ok'); this._renderStorage(); };
    $('stClearNPC').onclick = async (e) => { if (!armed(e.currentTarget)) return; lab.npcDS.clear(); await lab.npcDS.wipeStorage(); this.toast('NPC 데이터 삭제됨', 'ok'); this._renderStorage(); };
    $('stPrune').onclick = async () => {
      for (const kind of ['ai', 'npc']) {
        const vs = await lab.listVersions(kind);
        const old = vs.slice(0, Math.max(0, vs.length - 5));
        for (const v of old) await lab.deleteVersion(kind, v.version);
      }
      this._renderStorage();
    };
    $('stClearRec').onclick = async (e) => { if (!armed(e.currentTarget)) return; lab.state.evalRecords = []; lab.state.lossHistory = []; lab.state.best = { distance: 0, version: null, at: null }; await lab.saveState(); this.toast('기록 초기화됨', 'ok'); };

    const lists = await Promise.all([lab.listVersions('ai'), lab.listVersions('npc')]);
    const render = (kind, vs) => vs.slice().reverse().map((v) => `<div class="ver">
      <b>${kind.toUpperCase()} v${v.version}</b>${(kind === 'ai' ? lab.aiVersion : lab.npcVersion) === v.version ? ' <span class="tag ai">사용 중</span>' : ''}${kind === 'ai' && v.format !== AI_MODEL_FORMAT ? ' <span class="tag" title="센서 스태킹·보조 헤드 이전 형식 — 불러올 수 없음">구형식</span>' : ''}
      <span class="grow"><small>${new Date(v.createdAt).toLocaleString()} · ${v.samples ?? '-'}샘플 · ${v.epochs ?? '-'}ep · val ${v.val !== undefined ? ex(v.val) : '-'} ${v.note ? '· ' + v.note : ''}</small></span>
      <button data-load="${kind}:${v.version}">불러오기</button><button data-del="${kind}:${v.version}">삭제</button></div>`).join('') || `<small>${kind.toUpperCase()} 저장 버전 없음</small>`;
    $('versionLists').innerHTML = `<h4>실험용 AI 모델 버전</h4>${render('ai', lists[0])}<h4 style="margin-top:8px">NPC 공통 모델 버전</h4>${render('npc', lists[1])}`;
    $('versionLists').querySelectorAll('button[data-load]').forEach((b) => b.onclick = async () => {
      const [k, v] = b.dataset.load.split(':');
      if (k === 'ai') await lab.loadAIVersion(Number(v)); else await lab.loadNPCVersion(Number(v));
      this._renderStorage();
    });
    $('versionLists').querySelectorAll('button[data-del]').forEach((b) => b.onclick = async () => {
      const [k, v] = b.dataset.del.split(':');
      if (!armed(b)) return;
      await lab.deleteVersion(k, Number(v));
      this._renderStorage();
    });
  }

  _renderLog() {
    $('logList').innerHTML = `<div class="loglist">${this.lab.log.map((l) => `<div class="${l.kind}">[${l.t.toLocaleTimeString()}] ${l.msg}</div>`).join('')}</div>`;
  }
}

function lastAux(lab) {
  const h = [...lab.state.lossHistory].reverse().find((x) => x.model === 'ai' && x.lightAcc !== undefined);
  return h || null;
}

function countSplit(ds) {
  const r = ds.splitIndices();
  return { train: r.train.length, val: r.val.length };
}
