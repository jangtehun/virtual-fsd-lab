(function () {
'use strict';
const E = window.Emergent;
const SAVE_KEY = 'emergent.v1.save', AUTO_KEY = 'emergent.v1.autosave';
const TPS = 10; // ticks per second at 1x
const ACT_COLORS = ['#4fc3f7', '#ffd54f', '#81c784', '#ce93d8', '#f48fb1', '#00e676', '#ff8a65', '#ff1744', '#78909c', '#ff80ab'];
const ACT_KO = ['탐험', '먹이 탐색', '섭식', '추종', '교류', '먹이 공유', '도주', '경쟁', '휴식', '번식'];
const MEM_KO = ['먹이를 줌 →', '먹이를 받음 ←', '공격당함 ←', '공격함 →', '경쟁 패배 ←', '방어 성공 ←', '협력 ↔', '따라감 →', '추종받음 ←', '위험 목격', '먹이 장소', '혈연'];
const TILE_RGB = [[78, 118, 62], [36, 78, 46], [34, 70, 112], [128, 112, 86]];
const $ = (id) => document.getElementById(id);

let sim = null, running = true, speed = 1, acc = 0, lastT = null, selected = -1, frameN = 0;
let lastAutoSave = performance.now(), lastPanel = 0, lastStats = 0, lastChart = 0, lastLogKey = '';
let fpsAcc = 0, fpsN = 0, fps = 0, simMs = 0, ticksPerSec = 0, tickCount = 0, tpsT = performance.now();
const cv = $('cv'), ctx = cv.getContext('2d');
const off = document.createElement('canvas'); off.width = E.W; off.height = E.H;
const octx = off.getContext('2d'); const img = octx.createImageData(E.W, E.H);
const view = { zoom: 1, cx: 32, cy: 32, scale: 1, cw: 1, ch: 1, dpr: 1 };

// ---------------- world lifecycle ----------------
function newWorld(seed) {
  sim = E.createSim(seed >>> 0);
  selected = -1; acc = 0;
  buildAgentPanel();
  drawTerrain();
}
function trySave(key) {
  try {
    const t0 = performance.now();
    const s = JSON.stringify(sim.serialize());
    localStorage.setItem(key, s);
    $('saveInfo').textContent = `${key === SAVE_KEY ? '수동' : '자동'} 저장: tick ${sim.tick}, ${(s.length / 1024).toFixed(0)} KB, ${(performance.now() - t0).toFixed(0)} ms`;
    return true;
  } catch (e) { $('saveInfo').textContent = '저장 실패: ' + e.message; return false; }
}
function tryLoad(key) {
  try {
    const s = localStorage.getItem(key);
    if (!s) return false;
    sim = E.deserialize(JSON.parse(s));
    selected = -1; acc = 0;
    buildAgentPanel(); drawTerrain();
    sim.pushLog('world', `${key === SAVE_KEY ? '저장본' : '자동 저장본'}에서 복원 (tick ${sim.tick})`);
    $('seedIn').value = sim.seed;
    $('saveInfo').textContent = `복원 완료: tick ${sim.tick}`;
    return true;
  } catch (e) { $('saveInfo').textContent = '불러오기 실패: ' + e.message; return false; }
}

// ---------------- camera / input ----------------
function resize() {
  const r = cv.getBoundingClientRect();
  view.dpr = Math.min(2, window.devicePixelRatio || 1);
  view.cw = Math.max(1, r.width); view.ch = Math.max(1, r.height);
  cv.width = Math.round(view.cw * view.dpr); cv.height = Math.round(view.ch * view.dpr);
  const ch = $('chart'); const cr = ch.getBoundingClientRect();
  ch.width = Math.round(cr.width * view.dpr); ch.height = Math.round(90 * view.dpr);
  lastChart = 0;
}
function fitScale() { return Math.min(view.cw, view.ch) / 64; }
function clampView() {
  view.zoom = Math.max(1, Math.min(8, view.zoom));
  const half = 32 / view.zoom;
  view.cx = Math.max(half * 0.5, Math.min(64 - half * 0.5, view.cx));
  view.cy = Math.max(half * 0.5, Math.min(64 - half * 0.5, view.cy));
  if (view.zoom <= 1.001) { view.cx = 32; view.cy = 32; }
}
function toWorld(sx, sy) {
  const s = fitScale() * view.zoom;
  return { x: (sx - view.cw / 2) / s + view.cx, y: (sy - view.ch / 2) / s + view.cy };
}
const ptrs = new Map(); let gesture = null;
cv.addEventListener('pointerdown', (e) => {
  cv.setPointerCapture(e.pointerId);
  ptrs.set(e.pointerId, { x: e.offsetX, y: e.offsetY, x0: e.offsetX, y0: e.offsetY });
  if (ptrs.size === 1) gesture = { type: 'tap', moved: 0 };
  else if (ptrs.size === 2) {
    const [p, q] = [...ptrs.values()];
    gesture = { type: 'pinch', d0: Math.hypot(p.x - q.x, p.y - q.y), z0: view.zoom, mid: toWorld((p.x + q.x) / 2, (p.y + q.y) / 2) };
  }
  e.preventDefault();
});
cv.addEventListener('pointermove', (e) => {
  const p = ptrs.get(e.pointerId); if (!p) return;
  const dx = e.offsetX - p.x, dy = e.offsetY - p.y;
  p.x = e.offsetX; p.y = e.offsetY;
  if (!gesture) return;
  if (gesture.type === 'pinch' && ptrs.size >= 2) {
    const [a, b] = [...ptrs.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    view.zoom = gesture.z0 * d / Math.max(10, gesture.d0);
    clampView();
    const m = toWorld((a.x + b.x) / 2, (a.y + b.y) / 2);
    view.cx += gesture.mid.x - m.x; view.cy += gesture.mid.y - m.y; clampView();
  } else if (ptrs.size === 1) {
    gesture.moved += Math.abs(dx) + Math.abs(dy);
    if (gesture.moved > 8) {
      gesture.type = 'pan';
      const s = fitScale() * view.zoom;
      view.cx -= dx / s; view.cy -= dy / s; clampView();
    }
  }
  e.preventDefault();
});
function endPtr(e) {
  const p = ptrs.get(e.pointerId);
  ptrs.delete(e.pointerId);
  if (gesture && gesture.type === 'tap' && p && ptrs.size === 0) selectAt(p.x, p.y);
  if (ptrs.size === 0) gesture = null;
  else if (gesture && gesture.type === 'pinch') gesture = { type: 'pan', moved: 99 };
}
cv.addEventListener('pointerup', endPtr);
cv.addEventListener('pointercancel', endPtr);
cv.addEventListener('wheel', (e) => {
  e.preventDefault();
  const before = toWorld(e.offsetX, e.offsetY);
  view.zoom *= Math.exp(-e.deltaY * 0.0015); clampView();
  const after = toWorld(e.offsetX, e.offsetY);
  view.cx += before.x - after.x; view.cy += before.y - after.y; clampView();
}, { passive: false });
function selectAt(sx, sy) {
  const w = toWorld(sx, sy);
  const s = fitScale() * view.zoom;
  const R = Math.max(1.0, 22 / s);
  let best = null, bd = R * R;
  for (const a of sim.agents) {
    const d = (a.x - w.x) ** 2 + (a.y - w.y) ** 2;
    if (d < bd) { bd = d; best = a; }
  }
  selected = best ? best.id : -1;
  buildAgentPanel();
}

// ---------------- controls ----------------
$('btnPlay').onclick = () => { running = !running; $('btnPlay').textContent = running ? '⏸ 정지' : '▶ 재개'; lastT = null; acc = 0; };
document.querySelectorAll('#speedSeg .btn').forEach(b => b.onclick = () => {
  speed = +b.dataset.speed;
  document.querySelectorAll('#speedSeg .btn').forEach(x => x.classList.toggle('on', x === b));
});
$('btnMore').onclick = () => { $('menu').classList.toggle('hidden'); requestAnimationFrame(resize); };
$('btnNew').onclick = () => { newWorld(+$('seedIn').value || 1); };
$('btnSave').onclick = () => trySave(SAVE_KEY);
$('btnLoad').onclick = () => { if (!tryLoad(SAVE_KEY)) $('saveInfo').textContent = '수동 저장본이 없습니다.'; };
$('btnDrought').onclick = () => sim.addDrought(0, 0, 32, 64, 0.05, 3000, 0.3);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { if ($('autoSave').checked) trySave(AUTO_KEY); }
  lastT = null; acc = 0; // never "catch up" a long absence
});
window.addEventListener('pagehide', () => { if ($('autoSave').checked) trySave(AUTO_KEY); });
window.addEventListener('resize', resize);
window.addEventListener('orientationchange', () => setTimeout(resize, 200));

// legend
$('legend').innerHTML = E.ACT_NAMES.map((n, i) => `<span><i style="background:${ACT_COLORS[i]}"></i>${ACT_KO[i]}</span>`).join('');

// ---------------- terrain ----------------
function drawTerrain() {
  const d = img.data, food = sim.food, type = sim.type, season = sim.season();
  const winter = season === 3 ? 0.28 : season === 2 ? 0.1 : 0;
  for (let i = 0; i < E.NT; i++) {
    const t = type[i], c = TILE_RGB[t];
    let r = c[0], g = c[1], b = c[2];
    if (t !== E.WATER) {
      const f = Math.min(1, food[i] / 1.6);
      r += (222 - r) * f * 0.75; g += (205 - g) * f * 0.75; b += (70 - b) * f * 0.75;
      if (sim.droughts.length && sim.droughtMul(i & 63, i >> 6) < 1) { r = r * 0.7 + 60; g = g * 0.65 + 30; b *= 0.6; }
    } else { const w = ((i * 7 + (sim.tick >> 4)) % 13) / 13; b += w * 10; }
    r += (225 - r) * winter; g += (230 - g) * winter; b += (238 - b) * winter;
    const k = i * 4; d[k] = r; d[k + 1] = g; d[k + 2] = b; d[k + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
}
function groupColor(id, a) { return `hsla(${(id * 137.508) % 360},80%,62%,${a})`; }

// ---------------- render ----------------
function render(alpha) {
  const dpr = view.dpr, s = fitScale() * view.zoom;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#0a0d12'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(dpr * s, 0, 0, dpr * s, dpr * (view.cw / 2 - view.cx * s), dpr * (view.ch / 2 - view.cy * s));
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, 64, 64);
  const lw = 1 / s;
  const P = new Map();
  for (const a of sim.agents) P.set(a.id, [a.px + (a.x - a.px) * alpha, a.py + (a.y - a.py) * alpha]);
  // groups
  for (const g of sim.groups) {
    let cx = 0, cy = 0, n = 0;
    for (const id of g.members) { const p = P.get(id); if (p) { cx += p[0]; cy += p[1]; n++; } }
    if (!n) continue; cx /= n; cy /= n;
    let r = 0; for (const id of g.members) { const p = P.get(id); if (p) r = Math.max(r, Math.hypot(p[0] - cx, p[1] - cy)); }
    ctx.beginPath(); ctx.arc(cx, cy, r + 1.2, 0, 6.283);
    ctx.fillStyle = groupColor(g.id, 0.10); ctx.fill();
    ctx.strokeStyle = groupColor(g.id, 0.55); ctx.lineWidth = 1.5 * lw; ctx.stroke();
    ctx.fillStyle = groupColor(g.id, 0.95); ctx.font = `${Math.max(1.1, 11 / s)}px sans-serif`;
    ctx.fillText('G' + g.id, cx + r + 0.6, cy - r - 0.3);
  }
  // signals
  if ($('showSignals').checked) {
    for (const sg of sim.signals) {
      const age = (sim.tick - sg.t) / 40; if (age > 1) continue;
      ctx.beginPath(); ctx.arc(sg.x, sg.y, 0.5 + age * 6, 0, 6.283);
      ctx.strokeStyle = sg.type === 0 ? `rgba(255,213,79,${1 - age})` : sg.type === 1 ? `rgba(255,82,82,${1 - age})` : `rgba(244,143,177,${(1 - age) * 0.7})`;
      ctx.lineWidth = 1.5 * lw; ctx.stroke();
    }
  }
  // follow links
  if ($('showLinks').checked) {
    ctx.strokeStyle = 'rgba(206,147,216,0.55)'; ctx.lineWidth = 1 * lw; ctx.beginPath();
    for (const a of sim.agents) {
      if (a.action !== E.FOLLOW) continue;
      const p = P.get(a.id), q = P.get(a.target); if (!q) continue;
      ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]);
    }
    ctx.stroke();
  }
  // selected relations
  const sel = selected >= 0 ? sim.idMap.get(selected) : null;
  if (sel) {
    const sp = P.get(sel.id);
    for (const [id, r] of sel.rel) {
      const q = P.get(id); if (!q) continue;
      const pos = r.friend * 0.6 + r.trust * 0.4, neg = Math.max(r.fear, r.rival);
      if (pos < 0.25 && neg < 0.2) continue;
      ctx.strokeStyle = neg > pos * 0.8 ? `rgba(255,82,82,${0.3 + neg * 0.7})` : `rgba(105,240,174,${0.2 + pos * 0.8})`;
      ctx.lineWidth = (1 + 2 * Math.max(pos, neg)) * lw;
      ctx.beginPath(); ctx.moveTo(sp[0], sp[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    }
    if (sel.action === E.EXPLORE || sel.action === E.SEARCH) {
      ctx.strokeStyle = 'rgba(255,255,255,0.6)'; ctx.lineWidth = lw; ctx.setLineDash([3 * lw, 3 * lw]);
      ctx.beginPath(); ctx.moveTo(sp[0], sp[1]); ctx.lineTo(sel.tx, sel.ty); ctx.stroke(); ctx.setLineDash([]);
    }
  }
  // agents
  for (const a of sim.agents) {
    const p = P.get(a.id), juv = sim.tick - a.born < sim.cfg.adultAge;
    const r = juv ? 0.28 : 0.42;
    ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 6.283);
    ctx.fillStyle = a.group > 0 ? groupColor(a.group, 1) : '#e0e4ea'; ctx.fill();
    ctx.lineWidth = Math.max(0.13, 2 * lw); ctx.strokeStyle = ACT_COLORS[a.action]; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(p[0] + a.hx * r * 1.6, p[1] + a.hy * r * 1.6);
    ctx.strokeStyle = 'rgba(0,0,0,0.6)'; ctx.lineWidth = Math.max(0.06, lw); ctx.stroke();
    if (a.health < 0.5) { ctx.fillStyle = 'rgba(255,60,60,0.9)'; ctx.fillRect(p[0] - 0.4, p[1] - r - 0.3, 0.8 * a.health, 0.12); }
  }
  if (sel) {
    const p = P.get(sel.id);
    ctx.beginPath(); ctx.arc(p[0], p[1], 0.9, 0, 6.283); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2 * lw; ctx.stroke();
  }
  // fx
  for (const f of sim.fx) {
    const age = (sim.tick - f.t) / 30; if (age > 1 || age < 0) continue;
    const al = 1 - age;
    ctx.lineWidth = 2 * lw;
    if (f.type === 'share') { ctx.strokeStyle = `rgba(0,230,118,${al})`; ctx.beginPath(); ctx.moveTo(f.x, f.y); ctx.lineTo(f.x2, f.y2); ctx.stroke(); }
    else if (f.type === 'fight') { ctx.strokeStyle = `rgba(255,23,68,${al})`; const k = 0.6 + age; ctx.beginPath(); ctx.moveTo(f.x - k, f.y - k); ctx.lineTo(f.x + k, f.y + k); ctx.moveTo(f.x + k, f.y - k); ctx.lineTo(f.x - k, f.y + k); ctx.stroke(); }
    else if (f.type === 'birth') { ctx.strokeStyle = `rgba(255,128,171,${al})`; ctx.beginPath(); ctx.arc(f.x, f.y, 0.5 + age * 2, 0, 6.283); ctx.stroke(); }
    else if (f.type === 'death') { ctx.strokeStyle = `rgba(200,200,200,${al})`; ctx.beginPath(); ctx.moveTo(f.x - 0.4, f.y); ctx.lineTo(f.x + 0.4, f.y); ctx.moveTo(f.x, f.y - 0.6); ctx.lineTo(f.x, f.y + 0.6); ctx.stroke(); }
  }
}

// ---------------- stats / panels ----------------
function fmtTime(t) {
  const d = Math.floor(t / 600), h = Math.floor((t % 600) / 25);
  return `${d}일 ${String(h).padStart(2, '0')}시`;
}
function updateStats() {
  const s = sim.summary();
  const items = [
    ['전체 개체(누적)', s.total], ['생존 개체', s.alive], ['평균 에너지', s.avgEnergy.toFixed(2)], ['평균 배고픔', s.avgHunger.toFixed(2)],
    ['형성된 무리', s.groups], ['관계 (유의미/상호결속)', `${s.rels}/${s.bonds}`], ['출생 / 사망', `${s.births} / ${s.deaths}`], ['경과 시간', fmtTime(s.tick)],
  ];
  $('stats').innerHTML = items.map(([k, v]) => `<div class="s"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
  const sea = ['봄', '여름', '가을', '겨울'][sim.season()];
  $('hud').textContent = `tick ${s.tick} · ${sea} · 세대 최대 ${s.maxGen} · ${speed}x${running ? '' : ' (정지)'} · ${fps.toFixed(0)} fps · sim ${simMs.toFixed(1)}ms/f · ${ticksPerSec.toFixed(0)} tick/s` + (sim.droughts.length ? ' · 가뭄' : '');
}
function bar(label, v, color, num) {
  return `<div>${label}</div><div class="bar"><b style="width:${Math.max(0, Math.min(1, v)) * 100}%;background:${color}"></b></div><div class="n">${num !== undefined ? num : v.toFixed(2)}</div>`;
}
function buildAgentPanel() {
  const el = $('agentPanel');
  const a = selected >= 0 && sim ? sim.idMap.get(selected) : null;
  if (!a) { el.innerHTML = '<div class="hint">개체를 탭/클릭하면 성격·욕구·행동·기억·관계를 볼 수 있습니다. 드래그로 이동, 핀치/휠로 확대.</div>'; return; }
  const tr = [['C', '호기심 Curiosity'], ['F', '두려움 Fear'], ['A', '공격성 Aggression'], ['S', '사회성 Sociability']];
  el.innerHTML = `<div class="ap"><div id="apHead"></div>
    <div class="sec">성격 (슬라이더로 수정 가능)</div>
    <div class="bars">${tr.map(([k, n]) => `<div>${n.split(' ')[0]}</div><input type="range" min="0" max="1" step="0.01" data-tr="${k}" value="${a[k]}"><div class="n" id="trv${k}">${a[k].toFixed(2)}</div>`).join('')}</div>
    <div id="apDyn"></div></div>`;
  el.querySelectorAll('input[data-tr]').forEach(inp => inp.addEventListener('input', () => {
    const b = sim.idMap.get(selected); if (!b) return;
    b[inp.dataset.tr] = +inp.value; $('trv' + inp.dataset.tr).textContent = (+inp.value).toFixed(2);
    sim.pushLog('world', `#${b.id} ${inp.dataset.tr} → ${(+inp.value).toFixed(2)} (사용자 수정)`);
  }));
  updateAgentPanel();
}
function updateAgentPanel() {
  const a = selected >= 0 ? sim.idMap.get(selected) : null;
  if (!a) { if (selected >= 0) { selected = -1; buildAgentPanel(); } return; }
  const now = sim.tick;
  const tgt = a.target >= 0 ? ` → #${a.target}` : '';
  $('apHead').innerHTML = `<h3>#${a.id} <span class="tag" style="background:${ACT_COLORS[a.action]}">${ACT_KO[a.action]} ${E.ACT_NAMES[a.action]}${tgt}</span></h3>
    <div class="sub">세대 ${a.gen} · 나이 ${((now - a.born) / 600).toFixed(1)}일${now - a.born < sim.cfg.adultAge ? ' (유년)' : ''} · ${a.group > 0 ? '무리 G' + a.group : '무리 없음'} · 부모 ${a.p1 ? '#' + a.p1 + ', #' + a.p2 : '최초 개체'} · 추종자 ${a.followers}</div>`;
  let h = '<div class="sec">욕구 · 상태</div><div class="bars">' +
    bar('배고픔', a.hunger, '#ffb74d') + bar('에너지', a.energy, '#4fc3f7') + bar('건강', a.health, '#81c784') +
    bar('휴대 먹이', a.carry / sim.cfg.carryCap, '#dce775', a.carry.toFixed(2)) + bar('경계(공포)', a.alarm, '#ff8a65') + '</div>';
  let mx = 0.0001; for (let k = 0; k < E.NACT; k++) mx = Math.max(mx, a.scores[k]);
  h += '<div class="sec">행동 효용 (마지막 결정)</div><div class="bars">';
  for (let k = 0; k < E.NACT; k++) h += bar(ACT_KO[k], a.scores[k] / Math.max(1, mx), ACT_COLORS[k], a.scores[k].toFixed(2));
  h += '</div>';
  const mems = a.memory.map(m => [m, E.memEff(m, now)]).sort((p, q) => q[1] - p[1]).slice(0, 7);
  h += '<div class="sec">주요 기억 (' + a.memory.length + '/' + sim.cfg.memCap + ')</div><div class="lst">' +
    (mems.length ? mems.map(([m, e]) => `<div>${MEM_KO[m.type]} ${m.other > 0 ? '#' + m.other : `(${m.x.toFixed(0)},${m.y.toFixed(0)})`} · 강도 ${e.toFixed(2)} · ${((now - m.t) / 600).toFixed(1)}일 전${m.n > 1 ? ' ×' + m.n : ''}</div>`).join('') : '<div class="small">없음</div>') + '</div>';
  const rels = [...a.rel].map(([id, r]) => [id, r, r.friend + Math.abs(r.trust - sim.cfg.trust0) + r.fear + r.rival]).sort((p, q) => q[2] - p[2]).slice(0, 8);
  h += '<div class="sec">관계 (' + a.rel.size + '/' + sim.cfg.relCap + ') 신뢰/우정/공포/경쟁</div><div class="lst">' +
    (rels.length ? rels.map(([id, r]) => `<div>${sim.idMap.has(id) ? '#' + id : '<s>#' + id + '</s>'} · <span style="color:#8fd3ff">${r.trust.toFixed(2)}</span> / <span style="color:#69f0ae">${r.friend.toFixed(2)}</span> / <span style="color:#ff8a65">${r.fear.toFixed(2)}</span> / <span style="color:#ff5252">${r.rival.toFixed(2)}</span></div>`).join('') : '<div class="small">없음</div>') + '</div>';
  h += `<div class="sec">개체 통계</div><div class="small">공유 ${a.st.gave}회 / 받음 ${a.st.got}회 · 경쟁 승 ${a.st.won} / 패 ${a.st.lost} · 자녀 ${a.kids} · 탐험 구역 ${E.visitedCount(a)}/256 · 이동 ${a.st.dist.toFixed(0)}</div>`;
  $('apDyn').innerHTML = h;
  for (const k of ['C', 'F', 'A', 'S']) {
    const inp = document.querySelector(`input[data-tr="${k}"]`);
    if (inp && document.activeElement !== inp && Math.abs(+inp.value - a[k]) > 0.005) { inp.value = a[k]; $('trv' + k).textContent = a[k].toFixed(2); }
  }
}
function updateLog() {
  const L = sim.log; const key = L.length + ':' + (L.length ? L[L.length - 1].t + L[L.length - 1].text : '');
  if (key === lastLogKey) return; lastLogKey = key;
  const out = [];
  for (let i = L.length - 1; i >= 0 && out.length < 80; i--) {
    const e = L[i];
    out.push(`<div class="lg-${e.type}"><span class="t">${fmtTime(e.t)}</span>${e.text.replace(/</g, '&lt;')}</div>`);
  }
  $('log').innerHTML = out.join('');
}
function drawChart() {
  const c = $('chart'), g = c.getContext('2d'), w = c.width, hh = c.height;
  g.clearRect(0, 0, w, hh);
  const S = sim.stats.series.slice(-300);
  if (S.length < 2) return;
  let mx = 10; for (const p of S) mx = Math.max(mx, p.pop, p.groups * 5, p.fights / 50);
  const line = (f, col) => {
    g.beginPath(); S.forEach((p, i) => { const x = i / (S.length - 1) * w, y = hh - 4 - f(p) / mx * (hh - 8); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.strokeStyle = col; g.lineWidth = 1.5 * view.dpr; g.stroke();
  };
  line(p => p.fights / 50, '#ff6b6b'); line(p => p.groups * 5, '#c792ea'); line(p => p.pop, '#e8eef6');
  g.fillStyle = '#7d8a9b'; g.font = `${10 * view.dpr}px sans-serif`; g.fillText(String(Math.round(mx)), 2, 10 * view.dpr);
}

// ---------------- main loop (fixed timestep, decoupled render) ----------------
function frame(now) {
  requestAnimationFrame(frame);
  if (lastT === null) lastT = now;
  let dt = (now - lastT) / 1000; lastT = now;
  if (dt > 0.25) dt = 0.25; // tab switch / stall guard: never spiral
  fpsAcc += dt; fpsN++;
  if (fpsAcc >= 1) { fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0; }
  let alpha = 1;
  if (running) {
    acc += dt * TPS * speed;
    const t0 = performance.now(); let n = 0;
    while (acc >= 1) {
      sim.step(); acc -= 1; n++;
      if (performance.now() - t0 > 12) { acc = Math.min(acc, 1); break; } // frame budget
    }
    simMs = simMs * 0.9 + (performance.now() - t0) * 0.1;
    tickCount += n;
    alpha = Math.min(1, acc);
  }
  if (now - tpsT > 1000) { ticksPerSec = tickCount * 1000 / (now - tpsT); tickCount = 0; tpsT = now; }
  frameN++;
  if (frameN % 6 === 0) drawTerrain();
  render(alpha);
  if (now - lastStats > 250) { lastStats = now; updateStats(); updateLog(); }
  if (now - lastPanel > 300) { lastPanel = now; updateAgentPanel(); }
  if (now - lastChart > 1000) { lastChart = now; drawChart(); }
  if ($('autoSave').checked && now - lastAutoSave > 30000) { lastAutoSave = now; trySave(AUTO_KEY); }
}

// boot
const params = new URLSearchParams(location.search);
if (params.has('seed')) newWorld(+params.get('seed'));
else if (!tryLoad(AUTO_KEY)) newWorld(+$('seedIn').value);
resize();
updateStats();
window.__emergent = { get sim() { return sim; }, setSpeed: (s) => { speed = s; }, pause: (p) => { running = !p; }, view, selectId: (id) => { selected = id; buildAgentPanel(); }, trySave, tryLoad, SAVE_KEY, AUTO_KEY };
requestAnimationFrame(frame);
})();
