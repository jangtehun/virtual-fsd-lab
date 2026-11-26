// 캔버스 기반 센서/계기/그래프 그리기
import { CONFIG } from '../config.js';

const C = { grid: '#1e2430', dim: '#7c8697', blue: '#2f7bff', cyan: '#31d0ff', green: '#37e08a', red: '#ff4d5e', amber: '#ffb347', text: '#d7dde7' };

const camTmp = document.createElement('canvas');
export function drawCamera(ctx, rgb, w, h) {
  camTmp.width = w; camTmp.height = h;
  const t = camTmp.getContext('2d');
  const id = t.createImageData(w, h);
  for (let i = 0, j = 0; i < w * h; i++, j += 3) {
    id.data[i * 4] = rgb[j]; id.data[i * 4 + 1] = rgb[j + 1]; id.data[i * 4 + 2] = rgb[j + 2]; id.data[i * 4 + 3] = 255;
  }
  t.putImageData(id, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(camTmp, 0, 0, ctx.canvas.width, ctx.canvas.height);
}
export function cameraDataURL(rgb, w, h, cam) {
  const c = document.createElement('canvas');
  c.width = w * 2; c.height = h * 2;
  const ctx = c.getContext('2d');
  drawCamera(ctx, rgb, w, h);
  if (cam) drawSaliency(ctx, cam);
  return c.toDataURL();
}

// Grad-CAM 히트맵을 카메라 위에 반투명 열화상으로 겹침 (낮음: 투명 → 파랑 → 노랑 → 빨강: 높음)
const salTmp = document.createElement('canvas');
function heatColor(v) {
  const stops = [[0, 30, 60, 255], [0.5, 40, 200, 255], [0.75, 255, 220, 0], [1, 255, 40, 20]];
  let i = 0;
  while (i < stops.length - 2 && v > stops[i + 1][0]) i++;
  const [a, b] = [stops[i], stops[i + 1]], t = Math.min(1, Math.max(0, (v - a[0]) / (b[0] - a[0])));
  return [a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t];
}
export function drawSaliency(ctx, cam) {
  salTmp.width = cam.w; salTmp.height = cam.h;
  const t = salTmp.getContext('2d');
  const id = t.createImageData(cam.w, cam.h);
  // 표시용 대비 확장 (최솟값~최댓값 → 0~1): 근거가 넓게 퍼진 경우에도 상대적으로 가장 중요한 곳이 드러나게
  let lo = Infinity, hi = -Infinity;
  for (const x of cam.map) { if (x < lo) lo = x; if (x > hi) hi = x; }
  const span = hi - lo > 1e-6 ? hi - lo : 1;
  for (let i = 0; i < cam.map.length; i++) {
    const v = (cam.map[i] - lo) / span, [r, g, b] = heatColor(v);
    id.data[i * 4] = r; id.data[i * 4 + 1] = g; id.data[i * 4 + 2] = b;
    // 하위 절반은 투명 → 카메라 영상이 가려지지 않고 판단 근거가 된 곳만 강조
    id.data[i * 4 + 3] = Math.round(255 * 0.6 * Math.min(1, Math.max(0, (v - 0.5) / 0.4)));
  }
  t.putImageData(id, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;      // 8×8 → 부드럽게 확대
  ctx.drawImage(salTmp, 0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
}

function clear(ctx) { ctx.fillStyle = '#0a0d12'; ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); }

export function drawLidar(ctx, ranges, angles, maxR) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, cx = W / 2, cy = H * 0.58, sc = (H * 0.52) / maxR;
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (const r of [10, 20, 30, 40]) { if (r > maxR) continue; ctx.beginPath(); ctx.arc(cx, cy, r * sc, 0, Math.PI * 2); ctx.stroke(); }
  if (!ranges) return;
  ctx.fillStyle = 'rgba(49,208,255,0.12)';
  ctx.beginPath(); ctx.moveTo(cx, cy);
  const pts = [];
  for (let i = 0; i < ranges.length; i++) {
    const a = angles[i], r = ranges[i] * sc;
    const x = cx + Math.sin(a) * r, y = cy - Math.cos(a) * r;
    pts.push([x, y, ranges[i]]);
    ctx.lineTo(x, y);
  }
  ctx.closePath(); ctx.fill();
  for (const [x, y, r] of pts) {
    ctx.strokeStyle = r < 8 ? 'rgba(255,77,94,0.7)' : 'rgba(49,208,255,0.35)';
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x, y); ctx.stroke();
    ctx.fillStyle = r < 8 ? C.red : C.cyan; ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
  }
  ctx.fillStyle = '#fff'; ctx.fillRect(cx - 3, cy - 6, 6, 12);
  const minR = Math.min(...ranges);
  ctx.fillStyle = C.dim; ctx.font = '10px sans-serif';
  ctx.fillText(`min ${minR.toFixed(1)}m`, 4, H - 4);
}

export function drawRadar(ctx, targets, range, fovDeg) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, cx = W / 2, cy = H - 10, sc = (H - 20) / range;
  const half = (fovDeg * Math.PI) / 360;
  ctx.strokeStyle = C.grid;
  for (const r of [20, 40, 60]) { if (r > range) continue; ctx.beginPath(); ctx.arc(cx, cy, r * sc, -Math.PI / 2 - half, -Math.PI / 2 + half); ctx.stroke(); }
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.sin(-half) * range * sc, cy - Math.cos(half) * range * sc);
  ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.sin(half) * range * sc, cy - Math.cos(half) * range * sc); ctx.stroke();
  if (!targets) return;
  ctx.font = '10px sans-serif';
  targets.forEach((t) => {
    const x = cx + Math.sin(t.bearing) * t.dist * sc, y = cy - Math.cos(t.bearing) * t.dist * sc;
    const col = t.vr < -0.5 ? C.red : t.vr > 0.5 ? C.green : C.amber;
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillText(`${t.dist.toFixed(0)}m ${t.vr >= 0 ? '+' : ''}${t.vr.toFixed(1)}`, x + 5, y - 3);
  });
  ctx.fillStyle = '#fff'; ctx.fillRect(cx - 3, cy - 6, 6, 8);
  ctx.fillStyle = C.dim; ctx.fillText('빨강=접근 초록=멀어짐', 4, 12);
}

export function drawSpeed(ctx, kmh, targetKmh) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, cx = W / 2, cy = H * 0.72, r = W * 0.4;
  const max = 60, a0 = Math.PI * 0.8, a1 = Math.PI * 2.2;
  ctx.lineWidth = 6; ctx.strokeStyle = C.grid;
  ctx.beginPath(); ctx.arc(cx, cy, r, a0, a1); ctx.stroke();
  ctx.strokeStyle = C.blue;
  ctx.beginPath(); ctx.arc(cx, cy, r, a0, a0 + (a1 - a0) * Math.min(1, kmh / max)); ctx.stroke();
  if (targetKmh !== undefined && targetKmh !== null) {
    const at = a0 + (a1 - a0) * Math.min(1, targetKmh / max);
    ctx.strokeStyle = C.green; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx + Math.cos(at) * (r - 7), cy + Math.sin(at) * (r - 7)); ctx.lineTo(cx + Math.cos(at) * (r + 7), cy + Math.sin(at) * (r + 7)); ctx.stroke();
  }
  ctx.fillStyle = '#fff'; ctx.font = 'bold 22px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText(kmh.toFixed(0), cx, cy + 6);
  ctx.font = '10px sans-serif'; ctx.fillStyle = C.dim; ctx.fillText('km/h', cx, cy + 20);
  ctx.textAlign = 'left';
}

export function drawWheel(ctx, steerAngle, cmd) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, cx = W / 2, cy = H / 2, r = W * 0.38;
  const rot = (steerAngle / CONFIG.vehicle.maxSteerAngle) * Math.PI * 0.75;
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(rot);
  ctx.strokeStyle = '#cfd6e2'; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.arc(0, 0, r, 0, Math.PI * 2); ctx.stroke();
  ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(-r, 0); ctx.lineTo(r, 0); ctx.moveTo(0, 0); ctx.lineTo(0, r); ctx.stroke();
  ctx.fillStyle = C.blue; ctx.fillRect(-3, -r - 4, 6, 8);
  ctx.restore();
  ctx.fillStyle = C.dim; ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText(`${((steerAngle * 180) / Math.PI).toFixed(1)}°`, cx, H - 2);
  ctx.textAlign = 'left';
}

// 손실 그래프: 각 기록은 실제 학습 루프에서 측정한 값
export function drawLoss(ctx, hist, live) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, L = 44, B = 18, T = 8, R = 8;
  const data = hist.slice(-80);
  ctx.font = '10px sans-serif'; ctx.fillStyle = C.dim;
  if (!data.length) { ctx.fillText('아직 학습 기록이 없습니다. 데이터 수집 후 학습을 실행하세요.', L, H / 2); return; }
  const vals = data.flatMap((d) => [d.train, d.val]).filter((v) => isFinite(v) && v > 0);
  const lmin = Math.log10(Math.min(...vals)), lmax = Math.log10(Math.max(...vals));
  const span = Math.max(0.3, lmax - lmin);
  const y = (v) => T + (H - T - B) * (1 - (Math.log10(v) - lmin) / span);
  const x = (i) => L + ((W - L - R) * i) / Math.max(1, data.length - 1);
  ctx.strokeStyle = C.grid;
  for (let k = 0; k <= 4; k++) {
    const lv = lmin + (span * k) / 4, yy = y(10 ** lv);
    ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(W - R, yy); ctx.stroke();
    ctx.fillText((10 ** lv).toExponential(1), 2, yy + 3);
  }
  let prev = null;
  data.forEach((d, i) => {
    const key = d.model + d.version;
    if (key !== prev) {
      ctx.strokeStyle = '#2a3242'; ctx.beginPath(); ctx.moveTo(x(i), T); ctx.lineTo(x(i), H - B); ctx.stroke();
      ctx.fillStyle = d.model === 'ai' ? C.blue : C.amber;
      ctx.fillText(`${d.model.toUpperCase()} v${d.version}`, x(i) + 2, H - 4);
      prev = key;
    }
  });
  const line = (k, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    let started = false;
    data.forEach((d, i) => { if (!isFinite(d[k]) || d[k] <= 0) return; if (!started) { ctx.moveTo(x(i), y(d[k])); started = true; } else ctx.lineTo(x(i), y(d[k])); });
    ctx.stroke();
    data.forEach((d, i) => { if (isFinite(d[k]) && d[k] > 0) { ctx.fillStyle = col; ctx.fillRect(x(i) - 2, y(d[k]) - 2, 4, 4); } });
    ctx.lineWidth = 1;
  };
  line('train', C.blue); line('val', C.amber);
  ctx.fillStyle = C.blue; ctx.fillText('■ Train', W - 110, 14);
  ctx.fillStyle = C.amber; ctx.fillText('■ Validation', W - 64, 14);
  if (live) { ctx.fillStyle = C.text; ctx.fillText(`배치 손실 ${live.toExponential(2)}`, L + 4, 14); }
}

export function drawGrowth(ctx, recs) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, L = 40, B = 30, T = 14, R = 36;
  ctx.font = '10px sans-serif'; ctx.fillStyle = C.dim;
  if (!recs.length) { ctx.fillText('벤치마크 평가를 실행하면 버전별 성장 기록이 표시됩니다.', L, H / 2); return; }
  const data = recs.slice(-16);
  const maxD = Math.max(50, ...data.map((r) => r.bestRun));
  const bw = (W - L - R) / data.length;
  data.forEach((r, i) => {
    const h = ((H - T - B) * r.bestRun) / maxD;
    ctx.fillStyle = 'rgba(47,123,255,0.7)';
    ctx.fillRect(L + i * bw + 3, H - B - h, bw - 6, h);
    ctx.fillStyle = C.text; ctx.textAlign = 'center';
    ctx.fillText(`${r.bestRun.toFixed(0)}`, L + i * bw + bw / 2, H - B - h - 3);
    ctx.fillStyle = C.dim;
    ctx.fillText(r.model.split(' ')[0], L + i * bw + bw / 2, H - B + 12);
    ctx.fillText(`충돌${r.collisions}`, L + i * bw + bw / 2, H - B + 24);
    ctx.textAlign = 'left';
  });
  ctx.strokeStyle = C.green; ctx.lineWidth = 2; ctx.beginPath();
  let st = false;
  data.forEach((r, i) => {
    if (r.successRate === null || r.successRate === undefined) return;
    const yy = T + (H - T - B) * (1 - r.successRate);
    const xx = L + i * bw + bw / 2;
    if (!st) { ctx.moveTo(xx, yy); st = true; } else ctx.lineTo(xx, yy);
  });
  ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = C.blue; ctx.fillText('■ 최장 무사고 거리(m)', L, 10);
  ctx.fillStyle = C.green; ctx.fillText('— 목적지 성공률', L + 130, 10);
  ctx.fillStyle = C.dim; ctx.fillText('100%', W - R + 4, T + 4); ctx.fillText('0%', W - R + 4, H - B);
}

export function drawSeries(ctx, s) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height;
  if (!s || !s.t.length) return;
  const t0 = s.t[0], t1 = 0;
  const x = (t) => 4 + ((W - 8) * (t - t0)) / (t1 - t0 || 1);
  const half = H / 2;
  const plot = (arr, col, y0, hgt, sym) => {
    ctx.strokeStyle = col; ctx.beginPath();
    arr.forEach((v, i) => { const yy = sym ? y0 + hgt / 2 - (v * hgt) / 2 : y0 + hgt - v * hgt; if (i) ctx.lineTo(x(s.t[i]), yy); else ctx.moveTo(x(s.t[i]), yy); });
    ctx.stroke();
  };
  ctx.strokeStyle = C.grid; ctx.strokeRect(0.5, 0.5, W - 1, half - 1); ctx.strokeRect(0.5, half + 0.5, W - 1, half - 1);
  plot(s.exS, C.green, 2, half - 4, true); plot(s.aiS, C.blue, 2, half - 4, true);
  plot(s.exB, C.green, half + 2, half - 4, false); plot(s.aiB, C.blue, half + 2, half - 4, false);
  ctx.font = '9px sans-serif'; ctx.fillStyle = C.dim;
  ctx.fillText('조향', 4, 10); ctx.fillText('제동', 4, half + 10);
  ctx.fillStyle = C.blue; ctx.fillText('AI', W - 40, 10); ctx.fillStyle = C.green; ctx.fillText('전문가', W - 26, 10);
}

// 자가진화 세대별 적합도: 세대 최고(Best)·세대 평균(Mean) = 그 세대의 학습 시드 점수, 챔피언 = 고정 검증 시드 점수
export function drawEvo(ctx, hist) {
  clear(ctx);
  const W = ctx.canvas.width, H = ctx.canvas.height, L = 46, B = 20, T = 18, R = 10;
  ctx.font = '10px sans-serif'; ctx.fillStyle = C.dim;
  if (!hist.length) { ctx.fillText('아직 세대 기록이 없습니다. [진화 시작]을 누르면 세대마다 점이 찍힙니다.', L, H / 2); return; }
  const data = hist.slice(-200);
  const vals = data.flatMap((d) => [d.best, d.mean, d.champ]).filter(isFinite);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 10) { const c = (hi + lo) / 2; lo = c - 5; hi = c + 5; }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const x = (i) => L + ((W - L - R) * i) / Math.max(1, data.length - 1);
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.dim;
  for (let k = 0; k <= 4; k++) {
    const v = lo + ((hi - lo) * k) / 4, yy = y(v);
    ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(W - R, yy); ctx.stroke();
    ctx.fillText(v.toFixed(0), 4, yy + 3);
  }
  if (lo < 0 && hi > 0) { ctx.strokeStyle = '#3a4252'; ctx.beginPath(); ctx.moveTo(L, y(0)); ctx.lineTo(W - R, y(0)); ctx.stroke(); }
  ctx.fillStyle = C.dim; ctx.textAlign = 'center';
  const step = Math.max(1, Math.ceil(data.length / 8));
  data.forEach((d, i) => { if (i % step === 0 || i === data.length - 1) ctx.fillText(String(d.gen), x(i), H - 6); });
  ctx.textAlign = 'left';
  const line = (k, col, w, dots) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    data.forEach((d, i) => { if (i) ctx.lineTo(x(i), y(d[k])); else ctx.moveTo(x(i), y(d[k])); });
    ctx.stroke(); ctx.lineWidth = 1;
    if (dots && data.length < 60) data.forEach((d, i) => { ctx.fillStyle = col; ctx.fillRect(x(i) - 1.5, y(d[k]) - 1.5, 3, 3); });
  };
  line('mean', C.blue, 2, true); line('best', C.amber, 2, true); line('champ', C.green, 1.5, false);
  data.forEach((d, i) => { if (d.newChamp) { ctx.fillStyle = C.green; ctx.beginPath(); ctx.arc(x(i), y(d.champ), 3, 0, 7); ctx.fill(); } });
  ctx.fillStyle = C.amber; ctx.fillText('— 세대 최고 Best', L, 11);
  ctx.fillStyle = C.blue; ctx.fillText('— 세대 평균 Mean', L + 100, 11);
  ctx.fillStyle = C.green; ctx.fillText('— 챔피언 (고정 검증 시드)', L + 200, 11);
  ctx.fillStyle = C.dim; ctx.fillText('세대', W - R - 22, H - 6);
}
