// ============================================================================
//  V3 PPO 탭 · 툴바 (8단계): 챔피언 관전(L1~L3) · 브라우저 블라인드 평가 · Node 학습 성적표 · 관측 시각화
// ============================================================================
import { LEVELS, REASON_KO, tallySummary, OBS_SEG } from '../rl/ppoWatch.js';

const $ = (id) => document.getElementById(id);
const pct = (x) => (x === null || x === undefined ? '-' : (x * 100).toFixed(0) + '%');
const cm = (x) => (x === null || x === undefined ? '-' : (x * 100).toFixed(1) + 'cm');
const reasons = (r) => Object.entries(r || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${REASON_KO[k] || k} ${v}`).join(' · ') || '없음';

// 성적표 행 (Node 평가 리포트 · 브라우저 평가 공통 형식)
function row(name, e) {
  if (!e) return '';
  const sig = e.signals ?? (e.signals === 0 ? 0 : null);
  return `<tr><td>${name}</td><td><b>${e.ok ?? Math.round(e.completion * e.n)}/${e.n}</b> (${pct(e.completion)})</td>` +
    `<td>${sig === null ? '-' : `${e.redViol ?? 0}/${sig}`} ${e.redViolRate !== undefined ? `(${pct(e.redViolRate)})` : ''}</td>` +
    `<td>${e.turnMiss !== undefined ? `${e.turnMiss}/${e.turnTotal ?? (e.turns ?? 0) + e.turnMiss}` : '-'} ${e.turnViolRate !== undefined ? `(${pct(e.turnViolRate)})` : ''}</td>` +
    `<td>${e.collisionRate !== undefined ? pct(e.collisionRate) : e.reasons && e.n ? pct((e.reasons.collision || 0) / e.n) : '-'}</td>` +
    `<td>${cm(e.laneErr)}</td><td>${(e.meanDist ?? 0).toFixed(0)}m</td><td class="hint">${reasons(e.reasons)}</td></tr>`;
}
const HEAD = '<tr><td>레벨</td><td>완주</td><td>신호 위반</td><td>회전 위반</td><td>충돌률</td><td>차선 오차</td><td>평균 주행</td><td>실패 원인</td></tr>';

export function bindPPO(ui) {
  const lab = ui.lab;
  const start = async (lv) => {
    try {
      const m = await lab.startPPOWatch($('ppoModel').value, lv);
      ui.setViewport(true); ui.showTab('ppo');
      ui.toast(`${m.label} · ${LEVELS[lv].name}: 처음 보는 블라인드 시드 50개를 차례로 (교관·전문가 OFF)`, 'ok');
    } catch (e) { ui.toast(e.message, 'err'); }
  };
  document.querySelectorAll('#toolbar button[data-ppo]').forEach((b) => b.addEventListener('click', async () => {
    if (b.dataset.ppo !== 'eval') return start(Number(b.dataset.ppo));
    if (lab.ppoEval && lab.ppoEval.running) { lab.ppoEval.cancel = true; ui.toast('블라인드 평가 중단', 'warn'); return; }
    ui.showTab('ppo');
    try {
      ui.toast('블라인드 평가 시작: L1~L3 × 50시드 (화면은 계속 동작, 시간이 걸립니다)', 'ok');
      await lab.runPPOEval($('ppoModel').value, [1, 2, 3], 50, () => { ui._ppoDirty = true; });
      ui._ppoDirty = true;
    } catch (e) { ui.toast(e.message, 'err'); }
  }));
  // 기본 화면: PPO 엔진이면 챔피언이 L1 블라인드 시드를 운전하는 모습부터 (실패해도 도시 전문가 주행은 그대로)
  if (lab.engine === 'ppo') lab.startPPOWatch('champion', 1).then(() => { ui._ppoDirty = true; }).catch((e) => ui.toast(e.message, 'err'));
  $('ppoModel').addEventListener('change', () => { if (lab.mode === 'ppowatch' && lab.ppoWatch) start(lab.ppoWatch.level); else ui._ppoDirty = true; });
}

export function renderPPO(ui) {
  const lab = ui.lab, W = lab.ppoWatch, ev = lab.ppoEval, key = $('ppoModel').value;
  const model = lab._ppoModels && lab._ppoModels[key];
  const M = model && model.meta, mt = M && M.metrics;
  let h = '<h4>V3 PPO — 물리 센서 135차원(45 × 3프레임)만 보는 정책 · 운전 규칙 코드 없음</h4>';
  if (M) {
    h += `<table class="evo-kv ppo-card"><tr><td>모델</td><td><b>${model.label}</b> · ${M.champion ?? '-'} · 학습 ${M.trainedAt ? M.trainedAt.slice(0, 16).replace('T', ' ') : '-'} · 레벨 ${(M.levels || [1, 2]).join('·')}</td></tr>` +
      `<tr><td>구조</td><td>Actor ${M.layers.map((l) => l.in).join('→')}→${M.layers[M.layers.length - 1].out} · σ ${M.logStd.map((x) => Math.exp(x).toFixed(2)).join('/')}${M.asymmetricCritic ? ' · 학습 시 비대칭 Critic(특권 9차원, 파일에는 Actor만)' : ''}</td></tr>` +
      `${mt && mt.gate ? `<tr><td>통과 기준</td><td>L3 완주 ≥ ${pct(mt.gate.l3)} · L1/L2 퇴보 ≤ ${mt.gate.retain}시드 → <b>${mt.gate.pass ? '통과' : '미통과'}</b></td></tr>` : ''}</table>`;
    const blind = mt && (mt.blind || mt.ppo);
    if (blind) h += `<h4>Node 학습기 블라인드 평가 (시드 ${mt.evalSeeds ?? '900000~'}, 결정론 μ)</h4><div class="ppo-scroll"><table class="evo-kv">${HEAD}${[1, 2, 3].map((lv) => row('L' + lv, blind[lv])).join('')}</table></div>`;
  } else h += '<p class="hint">모델을 불러오려면 [L1 관전] 등을 누르세요.</p>';
  if (ev) {
    const res = ev.res || {};
    h += `<h4>브라우저 블라인드 평가 ${ev.running ? `진행 중 (L${ev.cur ? ev.cur.level : '-'} ${ev.cur ? ev.cur.seed : '-'}/${ev.n}) — 버튼을 다시 누르면 중단` : ev.cancel ? '(중단됨)' : '완료'} · ${ev.model.label}</h4><div class="ppo-scroll"><table class="evo-kv">${HEAD}${ev.levels.map((lv) => row('L' + lv, res[lv])).join('')}</table></div>`;
  }
  if (lab.mode === 'ppowatch' && W) {
    const env = W.env, T = tallySummary(W.tally);
    h += `<h4>관전 중: ${W.model.label} · ${LEVELS[W.level].name}</h4><table class="evo-kv ppo-card">` +
      `<tr><td>현재</td><td>블라인드 시드 ${W.seed} · ${env.t.toFixed(0)}/${LEVELS[W.level].seconds}초 · ${env.stats.dist.toFixed(0)}m · ${(env.ego.v * 3.6).toFixed(0)}km/h${env.nav && env.nav.turnCmd ? ` · 내비 ${env.nav.turnCmd < 0 ? '좌회전' : '우회전'}` : ''}${W.done ? ` · <b>${W.last.reason ? REASON_KO[W.last.reason] || W.last.reason : '60초 완주'}</b>` : ''}</td></tr>` +
      `<tr><td>지금까지</td><td>${T.n}개 시드: 완주 <b>${T.ok}</b> · ${reasons(T.reasons)}</td></tr>` +
      `<tr><td>최근</td><td class="hint">${W.history.map((r) => `${r.seed}: ${r.reason ? REASON_KO[r.reason] || r.reason : '완주'} ${r.dist.toFixed(0)}m`).join(' · ') || '-'}</td></tr></table>`;
  }
  h += '<p class="hint" style="text-align:left">관전·평가 모두 정책 평균 행동(μ)만 사용하고 교관·전문가는 조종하지 않습니다. 완주·위반 채점에만 시뮬레이터 판정을 씁니다. 시드 900000~900049는 학습에 쓰지 않은 블라인드 시드입니다.</p>';
  $('ppoInfo').innerHTML = h;
  drawPPOObs(ui.ctx.ppoObsCanvas, W ? W.frame() : null);
  if ($('ppoDbg') && $('ppoDbg').open) drawSensorDebug(ui.ctx.ppoDbgCanvas, W ? W.debug() : null);
  if (W) { const a = W.act; $('ppoAct').textContent = `정책 출력 μ: 조향 ${a[0].toFixed(2)} · 종방향 ${a[1].toFixed(2)} (× 7m/s²)`; } else $('ppoAct').textContent = '';
  document.querySelectorAll('#toolbar button[data-ppo]').forEach((b) => {
    b.classList.toggle('active', b.dataset.ppo === 'eval' ? !!(ev && ev.running) : lab.mode === 'ppowatch' && W && W.level === Number(b.dataset.ppo));
    if (b.dataset.ppo === 'eval') b.textContent = ev && ev.running ? '평가 중단' : '블라인드 평가';
  });
}

// 관측 시각화: 정책이 받는 최신 프레임 45차원 (정규화 전 원값)
export function drawPPOObs(ctx, f) {
  if (!ctx) return;
  const c = ctx.canvas, Wd = c.width, H = c.height;
  ctx.fillStyle = '#0d1117'; ctx.fillRect(0, 0, Wd, H);
  ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = '#8b949e';
  if (!f) { ctx.fillText('관전을 시작하면 정책 입력이 여기에 표시됩니다', 12, H / 2); return; }
  const groups = [
    ['거리 LiDAR 12', OBS_SEG.lidar, '#58a6ff', 1],
    ['노면 반사율 근 10 · 원 6', OBS_SEG.refl, '#e3b341', 1],
    ['신호 조도 R G B', OBS_SEG.light, null, 2.2],
    ['레이더 2×(거리·방위·상대속도)', OBS_SEG.radar, '#a371f7', 1.5],
    ['자차 속도·요레이트·직전 조향·가속', OBS_SEG.ego, '#3fb950', 1.5],
    ['내비 좌·직·우 · 회전까지', OBS_SEG.nav, '#f778ba', 1],
  ];
  const rowH = (H - 8) / groups.length;
  groups.forEach(([name, [a, b], col, scale], gi) => {
    const y = 4 + gi * rowH, x0 = 190, w = (Wd - x0 - 8) / (b - a);
    ctx.fillStyle = '#8b949e'; ctx.fillText(name, 8, y + rowH * 0.62);
    for (let i = a; i < b; i++) {
      const v = f[i], x = x0 + (i - a) * w;
      const colr = col || ['#ff5555', '#55ff77', '#5588ff'][i - a];
      const hgt = Math.max(-1, Math.min(1, v / scale)) * (rowH - 6) * 0.5;
      ctx.fillStyle = '#21262d'; ctx.fillRect(x + 1, y + 2, w - 2, rowH - 4);
      ctx.fillStyle = colr; ctx.fillRect(x + 1, y + rowH / 2 - Math.max(0, hgt), w - 2, Math.abs(hgt));
    }
  });
}

// 센서 디버그: 왼쪽 = LiDAR 빔 (회색 = 실제 거리, 색 = 측정 거리, 물체 종류별 색), 오른쪽 = 반사율 16칸 (막대 = 측정, 흰 눈금 = 정답)
const KIND_COL = { static: '#58a6ff', car: '#f0883e', ped: '#f778ba', none: '#30363d' };
export function drawSensorDebug(ctx, d) {
  if (!ctx) return;
  const c = ctx.canvas, W = c.width, H = c.height;
  ctx.fillStyle = '#0d1117'; ctx.fillRect(0, 0, W, H); ctx.font = '11px system-ui, sans-serif';
  if (!d) { ctx.fillStyle = '#8b949e'; ctx.fillText('관전 중에만 표시됩니다', 12, H / 2); $('ppoDbgTxt').textContent = ''; return; }
  const cx = 130, cy = H * 0.62, sc = (H * 0.55) / 40;
  ctx.fillStyle = '#8b949e'; ctx.fillText('LiDAR 28빔 (위 = 진행 방향)', 8, 14);
  let absN = 0, nN = 0, fails = 0;
  d.beams.forEach((b, i) => {
    const a = d.angles[i] - Math.PI / 2, dx = Math.cos(a), dz = Math.sin(a);
    ctx.strokeStyle = '#30363d'; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + dx * b.trueRange * sc, cy + dz * b.trueRange * sc); ctx.stroke();
    ctx.fillStyle = KIND_COL[b.kind]; ctx.beginPath(); ctx.arc(cx + dx * b.range * sc, cy + dz * b.range * sc, 2.5, 0, 7); ctx.fill();
    if (b.failed) fails++; else { absN += Math.abs(b.noise); nN++; }
  });
  ctx.fillStyle = '#fff'; ctx.fillRect(cx - 3, cy - 5, 6, 10);
  const x0 = 280, cw = (W - x0 - 10) / 16;
  ctx.fillStyle = '#8b949e'; ctx.fillText('노면 반사율 (근 10 · 원 6) · 막대 = 측정 · 흰 선 = 정답', x0, 14);
  d.refl.forEach((r, i) => {
    const x = x0 + i * cw, hgt = (H - 60) * r.measured, ht = (H - 60) * r.truth;
    ctx.fillStyle = i < 10 ? '#e3b341' : '#d29922'; ctx.fillRect(x + 1, H - 30 - hgt, cw - 2, hgt);
    ctx.fillStyle = '#fff'; ctx.fillRect(x + 1, H - 30 - ht, cw - 2, 2);
  });
  const lane = d.gtLaneErr === null ? '회전 경로 위' : `${(d.gtLaneErr * 100).toFixed(0)}cm`;
  $('ppoDbgTxt').textContent = `정답(디버그 전용, AI 미전달): 차선 중앙 오차 ${lane} · 조향 명령 ${d.steerCmd.toFixed(2)} · 실제 조향각 ${(d.steer * 57.3).toFixed(1)}° · LiDAR 관측 오차 평균 ${nN ? (absN / nN * 100).toFixed(1) : '-'}cm · 측정 실패(빈 공간) ${fails}/28 · ● 정적 ● 차량 ● 보행자. 카메라: V3 정책은 카메라를 입력으로 쓰지 않습니다(3D 화면이 시각 확인용).`;
}
