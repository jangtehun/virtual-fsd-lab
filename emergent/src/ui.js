(function () {
'use strict';
const E = window.Emergent;
const SAVE_KEY = 'emergent.v1.save', AUTO_KEY = 'emergent.v1.autosave';
const TPS = 10; // ticks per second at 1x
const ACT_COLORS = ['#4fc3f7', '#ffd54f', '#81c784', '#ce93d8', '#f48fb1', '#00e676', '#ff8a65', '#ff1744', '#78909c', '#ff80ab', '#ffb300', '#26c6da'];
const ACT_KO = ['탐험', '먹이 탐색', '섭식', '추종', '교류', '먹이 공유', '도주', '경쟁', '휴식', '번식', '저장고 기여', '저장고 인출'];
const MEM_KO = ['먹이를 줌 →', '먹이를 받음 ←', '공격당함 ←', '공격함 →', '경쟁 패배 ←', '방어 성공 ←', '협력 ↔', '따라감 →', '추종받음 ←', '위험 목격', '먹이 장소', '혈연', '무임승차 의심 ⚠', '저장고 기여 목격'];
const TILE_RGB = [[78, 118, 62], [36, 78, 46], [34, 70, 112], [128, 112, 86]];
const $ = (id) => document.getElementById(id);
const nm = E.nameOf;
const lk = (id) => sim.idMap.has(id) ? `<a class="nm" data-sel="${id}">${nm(id)}</a>` : `<s>${nm(id)}</s>`;
const ICON = { betrayal: '🗡️', repay: '🤝', revenge: '⚔️', rescue: '🍎', loss: '🕯️', era: '🏛️', group: '👥', gen: '🧬', hero: '🛡️', freeride: '🕵️', punish: '⚖️' };
const cam = { on: true, active: false, settling: false, follow: null, tx: 32, ty: 32, tz: 1, until: 0, wide: false, manualUntil: 0 };
let lastStoreHtml = '', lastApDyn = '', lastApHead = '', seenN = 0, lastStoryKey = '', lastTension = '', lastTensionT = 0;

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
  drawTerrain(); resetStory();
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
    buildAgentPanel(); drawTerrain(); resetStory();
    sim.pushLog('world', `${key === SAVE_KEY ? '저장본' : '자동 저장본'}에서 복원 (tick ${sim.tick})`);
    $('seedIn').value = sim.seed;
    $('saveInfo').textContent = `복원 완료: tick ${sim.tick}`;
    return true;
  } catch (e) { $('saveInfo').textContent = '불러오기 실패: ' + e.message; return false; }
}

function resetStory() { seenN = sim.story.length ? sim.story[sim.story.length - 1].n : 0; cam.active = false; cam.settling = false; cam.follow = null; lastStoryKey = ''; }
// ---------------- camera / input ----------------
function userCam() { cam.active = false; cam.settling = false; cam.follow = null; cam.manualUntil = performance.now() + 8000; }
function focusOn(x, y, id, auto) {
  const ok = id > 0 && sim.idMap.has(id);
  cam.tx = x; cam.ty = y; cam.tz = Math.max(view.zoom, 3); cam.active = true; cam.settling = false; cam.follow = ok ? id : null;
  cam.until = performance.now() + (auto ? 6000 : 9000); cam.wide = auto;
  if (ok) { selected = id; buildAgentPanel(); }
}
function updateCamera(now, dt) {
  if (cam.active) {
    if (cam.follow !== null) { const a = sim.idMap.get(cam.follow); if (a) { cam.tx = a.x; cam.ty = a.y; } else cam.follow = null; }
    if (now > cam.until) { cam.active = false; cam.follow = null; if (cam.wide) { cam.tx = 32; cam.ty = 32; cam.tz = 1; cam.settling = true; } }
  }
  if (cam.active || cam.settling) {
    const k = 1 - Math.exp(-dt * 3);
    view.zoom += (cam.tz - view.zoom) * k; view.cx += (cam.tx - view.cx) * k; view.cy += (cam.ty - view.cy) * k; clampView();
    if (!cam.active && Math.abs(view.zoom - cam.tz) < 0.03) cam.settling = false;
  }
}
function checkStoryCam(now) {
  const L = sim.story; if (!L.length || L[L.length - 1].n <= seenN) return;
  let best = null;
  for (let i = L.length - 1; i >= 0 && L[i].n > seenN; i--) if (!best || L[i].score > best.score) best = L[i];
  seenN = L[L.length - 1].n;
  if (!cam.on || cam.active || now < cam.manualUntil || !running || best.score < 2) return;
  focusOn(best.x, best.y, best.ids.length ? best.ids[0] : -1, true);
}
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
  cv.setPointerCapture(e.pointerId); userCam();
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
  e.preventDefault(); userCam();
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
$('btnPlay').onclick = () => { running = !running; $('btnPlay').textContent = running ? '⏸' : '▶'; lastT = null; acc = 0; };
document.querySelectorAll('#speedSeg .btn').forEach(b => b.onclick = () => {
  speed = +b.dataset.speed;
  document.querySelectorAll('#speedSeg .btn').forEach(x => x.classList.toggle('on', x === b));
});
$('btnCam').onclick = () => { cam.on = !cam.on; $('btnCam').classList.toggle('on', cam.on); if (!cam.on) { cam.active = false; cam.follow = null; } };
document.addEventListener('click', (e) => {
  const t = e.target.closest('[data-sel]');
  if (t) { const id = +t.dataset.sel, a = sim.idMap.get(id); if (a) focusOn(a.x, a.y, id, false); return; }
  const f = e.target.closest('[data-focus]');
  if (f) { const en = sim.story.find(x => x.n === +f.dataset.focus); if (en) focusOn(en.x, en.y, en.ids.find(i => sim.idMap.has(i)) || -1, false); }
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
  if (sim.cfg.storeOn) { // communal storehouse
    const sx = sim.storeX, sy = sim.storeY, fl = sim.store / sim.cfg.storeCap;
    ctx.fillStyle = '#3e2f1c'; ctx.fillRect(sx - 1.1, sy - 1.1, 2.2, 2.2);
    ctx.fillStyle = fl > 0.5 ? '#ffd54f' : fl > 0.2 ? '#ffb74d' : '#ff8a65'; ctx.fillRect(sx - 0.9, sy + 0.9 - 1.8 * fl, 1.8, 1.8 * fl);
    ctx.strokeStyle = '#d7b377'; ctx.lineWidth = 1.5 * lw; ctx.strokeRect(sx - 1.1, sy - 1.1, 2.2, 2.2);
    if (view.zoom >= 1.5) { ctx.fillStyle = '#ffe0b2'; ctx.font = `${Math.max(0.9, 10 / s)}px sans-serif`; ctx.textAlign = 'center'; ctx.fillText('저장고', sx, sy - 1.4); ctx.textAlign = 'left'; }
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
  const hl = sim.story.length ? sim.story[sim.story.length - 1] : null;
  if (hl && sim.tick - hl.t < 250) {
    const ag = (sim.tick - hl.t) / 250, pr = hl.ids.length ? P.get(hl.ids[0]) : null, hx = pr ? pr[0] : hl.x, hy = pr ? pr[1] : hl.y;
    ctx.beginPath(); ctx.arc(hx, hy, 1.2 + ag * 2.5, 0, 6.283); ctx.strokeStyle = `rgba(255,213,79,${1 - ag})`; ctx.lineWidth = 2.5 * lw; ctx.stroke();
  }
  const fs = Math.max(0.8, 10 / s), showAll = view.zoom >= 2.5, named = new Set();
  if (sel) { named.add(sel.id); for (const [id, r] of sel.rel) if (r.friend * 0.6 + r.trust * 0.4 > 0.45 || Math.max(r.fear, r.rival) > 0.4) named.add(id); }
  if (hl && sim.tick - hl.t < 300) for (const id of hl.ids) named.add(id);
  ctx.font = `${fs}px sans-serif`; ctx.textAlign = 'center'; ctx.lineJoin = 'round'; ctx.lineWidth = fs * 0.28; ctx.strokeStyle = 'rgba(0,0,0,0.85)';
  const hw = view.cw / 2 / s + 1, hh = view.ch / 2 / s + 1;
  let vis = 0;
  if (showAll) for (const a of sim.agents) { const p = P.get(a.id); if (Math.abs(p[0] - view.cx) < hw && Math.abs(p[1] - view.cy) < hh) vis++; }
  const labelAll = showAll && vis <= 40;
  for (const a of sim.agents) {
    if (!labelAll && !named.has(a.id)) continue;
    const p = P.get(a.id); if (Math.abs(p[0] - view.cx) > hw || Math.abs(p[1] - view.cy) > hh) continue;
    const y = p[1] - (sim.tick - a.born < sim.cfg.adultAge ? 0.5 : 0.7);
    ctx.strokeText(nm(a.id), p[0], y); ctx.fillStyle = a.id === selected ? '#fff176' : '#e8eef6'; ctx.fillText(nm(a.id), p[0], y);
  }
  if (sel) {
    const p = P.get(sel.id), t = `${ACT_KO[sel.action]}${sel.target >= 0 ? ': ' + nm(sel.target) : ''}`;
    const w = ctx.measureText(t).width + fs * 0.9, h = fs * 1.5, bx = p[0] - w / 2, by = p[1] - 0.7 - fs * 2.7;
    ctx.fillStyle = 'rgba(14,17,22,0.85)'; ctx.fillRect(bx, by, w, h);
    ctx.strokeStyle = ACT_COLORS[sel.action]; ctx.lineWidth = lw; ctx.strokeRect(bx, by, w, h);
    ctx.fillStyle = '#fff'; ctx.fillText(t, p[0], by + h * 0.72);
  }
  ctx.textAlign = 'left';
  // fx
  for (const f of sim.fx) {
    const age = (sim.tick - f.t) / 30; if (age > 1 || age < 0) continue;
    const al = 1 - age;
    ctx.lineWidth = 2 * lw;
    if (f.type === 'share') { ctx.strokeStyle = `rgba(0,230,118,${al})`; ctx.beginPath(); ctx.moveTo(f.x, f.y); ctx.lineTo(f.x2, f.y2); ctx.stroke(); ctx.fillStyle = `rgba(0,230,118,${al})`; ctx.font = `${Math.max(1, 12 / s)}px sans-serif`; ctx.fillText('♥', (f.x + f.x2) / 2, (f.y + f.y2) / 2 - 0.4 - age); }
    else if (f.type === 'fight') { ctx.strokeStyle = `rgba(255,23,68,${al})`; const k = 0.6 + age; ctx.beginPath(); ctx.moveTo(f.x - k, f.y - k); ctx.lineTo(f.x + k, f.y + k); ctx.moveTo(f.x + k, f.y - k); ctx.lineTo(f.x - k, f.y + k); ctx.stroke(); }
    else if (f.type === 'deposit' || f.type === 'withdraw') { ctx.strokeStyle = f.type === 'deposit' ? `rgba(255,193,7,${al})` : `rgba(38,198,218,${al})`; ctx.beginPath(); ctx.arc(f.x, f.y, 0.4 + age * 1.6, 0, 6.283); ctx.stroke(); }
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
  lastApDyn = ''; lastApHead = '';
  const el = $('agentPanel');
  const a = selected >= 0 && sim ? sim.idMap.get(selected) : null;
  if (!a) { el.innerHTML = '<div class="hint">개체를 탭/클릭하면 성격·욕구·행동·기억·관계를 볼 수 있습니다. 드래그로 이동, 핀치/휠로 확대.</div>'; return; }
  const tr = [['C', '호기심 Curiosity'], ['F', '두려움 Fear'], ['A', '공격성 Aggression'], ['S', '사회성 Sociability']];
  el.innerHTML = `<div class="ap"><div id="apHead"></div>
    <div class="sec">성격 (슬라이더로 수정 가능)</div>
    <div class="bars">${tr.map(([k, n]) => `<div>${n.split(' ')[0]}</div><input type="range" min="0" max="1" step="0.01" data-tr="${k}" value="${a[k]}"><div class="n" id="trv${k}">${a[k].toFixed(2)}</div>`).join('')}</div>
    <div id="apDyn"></div>
    <div class="sec">관계망 (초록=호의 · 빨강=적대)</div><canvas id="ego"></canvas></div>`;
  el.querySelectorAll('input[data-tr]').forEach(inp => inp.addEventListener('input', () => {
    const b = sim.idMap.get(selected); if (!b) return;
    b[inp.dataset.tr] = +inp.value; $('trv' + inp.dataset.tr).textContent = (+inp.value).toFixed(2);
    sim.pushLog('world', `${nm(b.id)} ${inp.dataset.tr} → ${(+inp.value).toFixed(2)} (사용자 수정)`);
  }));
  updateAgentPanel();
}
function updateAgentPanel() {
  const a = selected >= 0 ? sim.idMap.get(selected) : null;
  if (!a) { if (selected >= 0) { selected = -1; buildAgentPanel(); } return; }
  const now = sim.tick;
  const tgt = a.target >= 0 ? ` → ${nm(a.target)}` : '';
  const headHtml = `<h3>${nm(a.id)} <span class="small">#${a.id}</span> <span class="tag" style="background:${ACT_COLORS[a.action]}">${ACT_KO[a.action]}${tgt}</span></h3>
    <div class="sub"><b style="color:#ffd54f">${E.epithet(a)}</b></div><div class="thought">💭 ${thought(a)}</div>
    <div class="sub">세대 ${a.gen} · 나이 ${((now - a.born) / 600).toFixed(1)}일${now - a.born < sim.cfg.adultAge ? ' (유년)' : ''} · ${a.group > 0 ? '무리 G' + a.group : '무리 없음'} · 부모 ${a.p1 ? lk(a.p1) + ', ' + lk(a.p2) : '최초 개체'} · 추종자 ${a.followers}</div>`;
  if (headHtml !== lastApHead) { lastApHead = headHtml; $('apHead').innerHTML = headHtml; }
  let h = '<div class="sec">욕구 · 상태</div><div class="bars">' +
    bar('배고픔', a.hunger, '#ffb74d') + bar('에너지', a.energy, '#4fc3f7') + bar('건강', a.health, '#81c784') +
    bar('휴대 먹이', a.carry / sim.cfg.carryCap, '#dce775', a.carry.toFixed(2)) + bar('경계(공포)', a.alarm, '#ff8a65') + '</div>';
  let mx = 0.0001; for (let k = 0; k < E.NACT; k++) mx = Math.max(mx, a.scores[k]);
  h += '<div class="sec">행동 효용 (마지막 결정)</div><div class="bars">';
  for (let k = 0; k < E.NACT; k++) h += bar(ACT_KO[k], a.scores[k] / Math.max(1, mx), ACT_COLORS[k], a.scores[k].toFixed(2));
  h += '</div>';
  const mems = a.memory.map(m => [m, E.memEff(m, now)]).sort((p, q) => q[1] - p[1]).slice(0, 7);
  h += '<div class="sec">주요 기억 (' + a.memory.length + '/' + sim.cfg.memCap + ')</div><div class="lst">' +
    (mems.length ? mems.map(([m, e]) => `<div>${MEM_KO[m.type]} ${m.other > 0 ? lk(m.other) : `(${m.x.toFixed(0)},${m.y.toFixed(0)})`} · 강도 ${e.toFixed(2)} · ${((now - m.t) / 600).toFixed(1)}일 전${m.n > 1 ? ' ×' + m.n : ''}</div>`).join('') : '<div class="small">없음</div>') + '</div>';
  const rels = [...a.rel].map(([id, r]) => [id, r, r.friend + Math.abs(r.trust - sim.cfg.trust0) + r.fear + r.rival]).sort((p, q) => q[2] - p[2]).slice(0, 8);
  h += '<div class="sec">관계 (' + a.rel.size + '/' + sim.cfg.relCap + ') 신뢰/우정/공포/경쟁</div><div class="lst">' +
    (rels.length ? rels.map(([id, r]) => `<div>${lk(id)} · <span style="color:#8fd3ff">${r.trust.toFixed(2)}</span> / <span style="color:#69f0ae">${r.friend.toFixed(2)}</span> / <span style="color:#ff8a65">${r.fear.toFixed(2)}</span> / <span style="color:#ff5252">${r.rival.toFixed(2)}</span></div>`).join('') : '<div class="small">없음</div>') + '</div>';
  h += `<div class="sec">개체 통계</div><div class="small">공유 ${a.st.gave}회 / 받음 ${a.st.got}회 · 경쟁 승 ${a.st.won} / 패 ${a.st.lost} · 자녀 ${a.kids} · 저장고 기여 ${a.contrib.toFixed(1)} / 인출 ${a.taken.toFixed(1)} · 탐험 구역 ${E.visitedCount(a)}/256 · 이동 ${a.st.dist.toFixed(0)}</div>`;
  const kids = sim.agents.filter(x => x.p1 === a.id || x.p2 === a.id);
  h += `<div class="sec">가계</div><div class="small">자녀 ${a.kids}명 (생존 ${kids.length}): ${kids.length ? kids.map(k => lk(k.id)).join(', ') : '없음'}</div>`;
  if (h !== lastApDyn) { lastApDyn = h; $('apDyn').innerHTML = h; }
  drawEgo(a);
  for (const k of ['C', 'F', 'A', 'S']) {
    const inp = document.querySelector(`input[data-tr="${k}"]`);
    if (inp && document.activeElement !== inp && Math.abs(+inp.value - a[k]) > 0.005) { inp.value = a[k]; $('trv' + k).textContent = a[k].toFixed(2); }
  }
}
function thought(a) {
  const r = a.target >= 0 ? a.rel.get(a.target) : null, T = a.target >= 0 ? nm(a.target) : '';
  const f = (v) => v.toFixed(2), rs = r ? `신뢰 ${f(r.trust)}, 우정 ${f(r.friend)}` : '아직 잘 모름';
  switch (a.action) {
    case E.FOLLOW: return `따라가는 중: ${T} (${rs})`;
    case E.SOCIAL: return `함께 있는 중: ${T} (${rs})`;
    case E.SHARE: { const b = sim.idMap.get(a.target); return `먹이를 나눠 주려는 중: ${T}${b ? ' (배고픔 ' + f(b.hunger) + ')' : ''} · ${rs}`; }
    case E.ESCAPE: { if (a.threatId >= 0) { const q = a.rel.get(a.threatId); return `도망 중: ${nm(a.threatId)}${q ? ' (공포 ' + f(q.fear) + ', 경쟁 ' + f(q.rival) + ')' : ''}`; } return `경보를 듣고 도망 중 (경계 ${f(a.alarm)})`; }
    case E.COMPETE: return `먹이를 두고 대결: ${T}${r ? ' (경쟁심 ' + f(r.rival) + ')' : ''} · 공격성 ${f(a.A)}, 배고픔 ${f(a.hunger)}`;
    case E.EAT: return `먹는 중 (배고픔 ${f(a.hunger)})`;
    case E.SEARCH: return `먹이를 찾는 중 (배고픔 ${f(a.hunger)})`;
    case E.EXPLORE: return `탐험 중 (호기심 ${f(a.C)}, 에너지 ${f(a.energy)})`;
    case E.CONTRIB: return `저장고에 먹이를 내러 가는 중 (휴대 ${a.carry.toFixed(2)}, 사회성 ${f(a.S)}, 누적 기여 ${f(a.contrib)})`;
    case E.WITHDRAW: return `저장고에서 꺼내러 가는 중 (배고픔 ${f(a.hunger)}, 누적 기여 ${f(a.contrib)} / 인출 ${f(a.taken)})`;
    case E.REST: return `쉬는 중 (에너지 ${f(a.energy)})`;
    case E.REPRO: return `짝짓기: ${T} (${rs})`;
  }
  return '';
}
function drawEgo(a) {
  const c = $('ego'); if (!c) return;
  const w = c.clientWidth || 300, h = 200, d = view.dpr;
  if (c.width !== Math.round(w * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
  const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
  const rels = [...a.rel].filter(([id]) => sim.idMap.has(id)).map(([id, r]) => [id, r, Math.max(r.friend * 0.6 + r.trust * 0.4, r.fear, r.rival)]).sort((p, q) => q[2] - p[2]).slice(0, 8);
  const cx = w / 2, cy = h / 2, R = Math.min(w / 2 - 38, h / 2 - 20);
  g.font = '10px sans-serif'; g.textAlign = 'center';
  rels.forEach(([id, r], i) => {
    const ang = i / rels.length * 6.283 - 1.57, x = cx + Math.cos(ang) * R, y = cy + Math.sin(ang) * R * 0.9;
    const pos = r.friend * 0.6 + r.trust * 0.4, neg = Math.max(r.fear, r.rival), hostile = neg > pos * 0.8;
    g.strokeStyle = hostile ? 'rgba(255,82,82,.8)' : 'rgba(105,240,174,.8)'; g.lineWidth = 1 + 3 * Math.max(pos, neg);
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
    const b = sim.idMap.get(id); g.fillStyle = b.group > 0 ? `hsl(${(b.group * 137.508) % 360},75%,60%)` : '#cfd8e3';
    g.beginPath(); g.arc(x, y, 6, 0, 6.283); g.fill();
    g.fillStyle = '#d7dde6'; g.fillText(nm(id), x, y + (y < cy ? -9 : 17));
  });
  g.fillStyle = '#fff176'; g.beginPath(); g.arc(cx, cy, 9, 0, 6.283); g.fill();
  g.fillStyle = '#fff176'; g.fillText(nm(a.id), cx, cy + 22);
  if (!rels.length) { g.fillStyle = '#7d8a9b'; g.fillText('아직 뚜렷한 관계가 없습니다', cx, cy + 30); }
}
function updateStory() {
  const L = sim.story, key = L.length ? L[L.length - 1].n + ':' + L.length : '';
  if (key === lastStoryKey) return; lastStoryKey = key;
  if (!L.length) return;
  $('story').innerHTML = L.slice(-12).reverse().map(e => `<div class="ev k${e.score}" data-focus="${e.n}">${ICON[e.kind] || '•'} <span class="t">${fmtTime(e.t)}</span>${e.text.replace(/</g, '&lt;')}</div>`).join('');
}
function updateStoreCard() {
  const w = $('storeWrap'); if (!sim.cfg.storeOn) { w.style.display = 'none'; return; } w.style.display = '';
  const st = sim.store, cap = sim.cfg.storeCap, S = sim.stats;
  $('storeNum').textContent = `${st.toFixed(1)} / ${cap}`; $('storeBar').style.width = (st / cap * 100) + '%';
  const ag = sim.agents, top = ag.filter(a => a.contrib > 0).sort((p, q) => q.contrib - p.contrib).slice(0, 3);
  const fr = ag.filter(a => sim.tick - a.born >= sim.cfg.adultAge && a.taken >= 0.3 && a.contrib < 0.3 * a.taken).sort((p, q) => (q.taken - q.contrib) - (p.taken - p.contrib)).slice(0, 3);
  const row = (a) => `<a class="nm" data-sel="${a.id}">${nm(a.id)}</a> (기여 ${a.contrib.toFixed(1)} / 인출 ${a.taken.toFixed(1)})`;
  const html = `누적 기여 ${S.depositAmt.toFixed(0)} · 인출 ${S.withdrawAmt.toFixed(0)} · 부패 ${S.spoiled.toFixed(0)} · 의심 ${S.accusations}건 · 처벌 ${S.punishments}건<br>` +
    `🛡️ 기여 순위: ${top.length ? top.map(row).join(', ') : '없음'}<br>🕵️ 무임승차 후보: ${fr.length ? fr.map(row).join(', ') : '없음'}`;
  if (html !== lastStoreHtml) { lastStoreHtml = html; $('storeCard').innerHTML = html; }
}
function updateTension() {
  const chips = [], s = sim.season(), left = (sim.cfg.seasonLen - sim.tick % sim.cfg.seasonLen) / 600, n = sim.agents.length;
  if (s === 2) chips.push(['warn', `❄ 겨울까지 ${left.toFixed(1)}일`]);
  else if (s === 3) chips.push(['bad', `❄ 겨울 · 먹이 재생 ↓ · ${left.toFixed(1)}일 남음`]);
  else chips.push(['ok', `${['봄', '여름'][s]} · 다음 계절까지 ${left.toFixed(1)}일`]);
  if (sim.cfg.storeOn) {
    const st = sim.store, cap = sim.cfg.storeCap;
    chips.push([s === 3 && st < 3 ? 'bad' : (s === 2 && st < 10) ? 'warn' : 'ok', `🏺 저장고 ${st.toFixed(1)}/${cap}${s === 3 && st < 3 ? ' · 바닥' : s === 2 && st < 10 ? ' · 겨울 대비 부족' : ''}`]);
  }
  let hungry = 0, weak = null, fsum = 0;
  for (const a of sim.agents) { if (a.hunger > 0.75) hungry++; if (a.health < 0.3 && (!weak || a.health < weak.health)) weak = a; }
  for (let i = 0; i < E.NT; i++) fsum += sim.food[i];
  const fpc = fsum / Math.max(1, n);
  chips.push([fpc < 4 ? 'bad' : fpc < 8 ? 'warn' : 'ok', `1마리당 먹이 ${fpc.toFixed(1)}`]);
  if (hungry) chips.push([hungry >= 5 ? 'bad' : 'warn', `굶주림 위기 ${hungry}마리`]);
  let fights = 0, alarms = 0;
  for (const f of sim.fx) if (f.type === 'fight' && sim.tick - f.t < 100) fights++;
  for (const g of sim.signals) if (g.type === 1) alarms++;
  if (fights) chips.push(['bad', `⚔ 충돌 ${fights}건`]);
  if (alarms) chips.push(['warn', `❗ 경보 ${alarms}건`]);
  if (weak) chips.push(['bad', `위독: <a class="nm" data-sel="${weak.id}">${nm(weak.id)}</a> (건강 ${weak.health.toFixed(2)})`]);
  if (n <= 12) chips.push(['bad', `개체 ${n}마리 · 멸종 위기`]);
  if (sim.droughts.length) chips.push(['bad', '🔥 가뭄']);
  const html = chips.map(([c, t]) => `<span class="chip ${c}">${t}</span>`).join('');
  if (html !== lastTension) { lastTension = html; $('tension').innerHTML = html; }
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
  checkStoryCam(now); updateCamera(now, dt);
  if (frameN % 6 === 0) drawTerrain();
  render(alpha);
  if (now - lastStats > 250) { lastStats = now; updateStats(); updateLog(); updateStory(); if (now - lastTensionT > 600) { lastTensionT = now; updateTension(); updateStoreCard(); } }
  if (now - lastPanel > (speed > 1 ? 800 : 300)) { lastPanel = now; updateAgentPanel(); }
  if (now - lastChart > 1000) { lastChart = now; drawChart(); }
  if ($('autoSave').checked && now - lastAutoSave > 30000) { lastAutoSave = now; trySave(AUTO_KEY); }
}

// boot
const params = new URLSearchParams(location.search);
if (params.has('seed')) newWorld(+params.get('seed'));
else if (!tryLoad(AUTO_KEY)) newWorld(+$('seedIn').value);
resize();
updateStats();
window.__emergent = { cam, focusOn, get sim() { return sim; }, setSpeed: (s) => { speed = s; }, pause: (p) => { running = !p; }, view, selectId: (id) => { selected = id; buildAgentPanel(); }, trySave, tryLoad, SAVE_KEY, AUTO_KEY };
requestAnimationFrame(frame);
})();
