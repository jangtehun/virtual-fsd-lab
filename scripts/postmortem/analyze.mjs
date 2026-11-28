// P9 사후 분석: trace.json(실패 직전 3초 기록)을 집계 — 학습 없음
//  node scripts/postmortem/analyze.mjs experiments/oss/postmortem/trace.json > experiments/oss/postmortem/analysis.json
import fs from 'node:fs';
const T = JSON.parse(fs.readFileSync(process.argv[2], 'utf8')), MAXB = 7, COMF = 3.5;
const group = (n) => (n === 'cand' ? 'cand' : n[0]);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const out = { red: {}, depart: {}, drive: {}, stall: {}, l2: {} };

// ---- 2. 적신호 위반 전수
for (const [name, M] of Object.entries(T.models)) for (const lv of [3, 5]) for (const ep of M.levels[lv]) {
  if (ep.reason !== 'redlight') continue;
  const w = ep.window, i0 = w.findIndex((x) => x.sig && x.sig.sinceYellow !== null && x.sig.stopDist > -0.5);
  const onsetInWindow = i0 > 0 && w[i0 - 1].sig && w[i0 - 1].sig.sinceYellow === null;
  const o = i0 >= 0 ? w[i0] : null, after = i0 >= 0 ? w.slice(i0) : [];
  const vAt = o ? o.v : null, dAt = o ? o.sig.stopDist : null, sinceY = o ? o.sig.sinceYellow : null;
  // 황색 시작 시점의 속도·거리로 환산 (창 안에서 이미 황색이면 그 시점까지 거꾸로 추정하지 않고 '창 시작 전 시작'으로 표시)
  const req = o ? (o.v * o.v) / (2 * Math.max(0.1, o.sig.stopDist)) : null;
  const vis = after.map((x) => x.light[0] - x.light[1]), minV = Math.min(...w.map((x) => x.v));
  const last = w.slice(-8);
  const rec = {
    model: name, level: lv, seed: ep.seed, failT: w[w.length - 1].t, onsetInWindow, sinceYellowAtFirst: sinceY, vAtFirst: vAt, stopDistAtFirst: dAt, reqDecel: req,
    feasible: req !== null ? req <= MAXB : null, comfortable: req !== null ? req <= COMF : null,
    stateSeq: [...new Set(after.map((x) => x.sig.state))].join('→'), lightRminusG_mean: mean(vis), lightRminusG_min: vis.length ? Math.min(...vis) : null,
    minV, stoppedThenWent: minV < 0.5, crossV: w[w.length - 1].v,
    accelCmd_last: mean(last.map((x) => x.act[1])), expertAccel_last: mean(last.map((x) => x.expert[1])), candAccel_last: mean(last.map((x) => x.cand[1])),
    accelCmd_afterOnset: mean(after.map((x) => x.act[1])), expertAccel_afterOnset: mean(after.map((x) => x.expert[1])), candAccel_afterOnset: mean(after.map((x) => x.cand[1])),
    reflNearMax_last: mean(last.map((x) => x.reflNearMax)), turnCmd: w[w.length - 1].turnCmd,
  };
  (out.red[group(name)] ||= []).push(rec);
}
// ---- 3. 차선 이탈 맥락
const ctxOf = (w) => {
  const L = w.slice(-15), e = w[w.length - 1];
  if (L.some((x) => x.onConn) || e.turnCmd !== 0) return 'turn';
  if (L.some((x) => x.sig && x.sig.stopDist < 30 && x.sig.stopDist > -25)) return 'intersection';
  if (L.some((x) => x.laneMismatch)) return 'laneChange/recenter';
  if (Math.min(...w.map((x) => x.accel ?? 0)) < -4 && e.accel > 0) return 'afterHardBrake';
  if (L.some((x) => x.lead && x.lead.gap < 12)) return 'nearObstacle';
  if (L.some((x) => x.curvature !== null && Math.abs(x.curvature) > 1 / 80)) return 'curve';
  return 'straight';
};
for (const [name, M] of Object.entries(T.models)) for (const lv of [2, 3, 5]) for (const ep of M.levels[lv]) {
  if (ep.reason !== 'departure' && ep.reason !== 'offroad') continue;
  const w = ep.window, ctx = ctxOf(w), L = w.slice(-15);
  const steerGap = mean(L.map((x) => Math.abs(x.act[0] - x.expert[0]))), candGap = mean(L.map((x) => Math.abs(x.act[0] - x.cand[0])));
  const errs = w.filter((x) => x.laneErr !== null).map((x) => Math.abs(x.laneErr));
  const obstacleAhead = L.some((x) => x.lead && x.lead.gap < 12 && x.v - x.lead.v > 0.5);
  (out.depart[group(name)] ||= []).push({ model: name, level: lv, seed: ep.seed, ctx, obstacleAhead, steerVsExpert: steerGap, steerVsCand: candGap, laneErrStart: errs[0] ?? null, laneErrEnd: errs[errs.length - 1] ?? null, v: w[w.length - 1].v });
}
// ---- 5. 주행 방식 (전체 에피소드)
for (const [name, M] of Object.entries(T.models)) for (const lv of [2, 3, 5]) {
  const eps = M.levels[lv], g = (out.drive[group(name)] ||= {})[lv] ||= { n: 0, dist: 0, time: 0, hb: 0, stop: 0, col: 0, dep: 0, stall: 0, red: 0, ok: 0, depObst: 0 };
  for (const e of eps) { g.n++; g.dist += e.dist; g.time += e.time; g.hb += e.hardBrakePerMin; g.stop += e.stopSec; if (!e.reason) g.ok++; if (e.reason === 'collision') g.col++; if (e.reason === 'stall') g.stall++; if (e.reason === 'redlight') g.red++; if (e.reason === 'departure' || e.reason === 'offroad') { g.dep++; const L = e.window.slice(-15); if (L.some((x) => x.lead && x.lead.gap < 12)) g.depObst++; } }
}
// ---- 정체(stall) 맥락
for (const [name, M] of Object.entries(T.models)) for (const lv of [3, 5]) for (const ep of M.levels[lv]) {
  if (ep.reason !== 'stall') continue;
  const w = ep.window, e = w[w.length - 1];
  const ctx = e.sig && e.sig.stopDist < 40 && e.sig.stopDist > -1 ? `signal ${e.sig.state} (정지선 ${e.sig.stopDist.toFixed(0)}m)` : e.lead && e.lead.gap < 20 ? `앞 장애물 ${e.lead.gap.toFixed(0)}m` : e.turnCmd ? 'turn' : 'open road';
  (out.stall[group(name)] ||= []).push({ model: name, level: lv, seed: ep.seed, ctx, accelCmd: mean(w.slice(-15).map((x) => x.act[1])), expertAccel: mean(w.slice(-15).map((x) => x.expert[1])), candAccel: mean(w.slice(-15).map((x) => x.cand[1])), lightRminusG: e.light[0] - e.light[1] });
}
fs.writeFileSync(process.argv[3] || 'experiments/oss/postmortem/analysis.json', JSON.stringify(out, null, 1));
// 요약 출력
for (const g of ['cand', 'M', 'N']) {
  const R = out.red[g] || [], n = R.length, f = (p) => R.filter(p).length;
  console.log(`[적신호] ${g}: ${n}건 · 황색/적색 시작이 창 안 ${f((r) => r.onsetInWindow)} · 정지 가능(≤7m/s²) ${f((r) => r.feasible)} · 편안 정지(≤3.5) ${f((r) => r.comfortable)} · 정지 후 출발 ${f((r) => r.stoppedThenWent)} · 조도 R−G 평균 ${mean(R.map((r) => r.lightRminusG_mean)).toFixed(2)} (최소 ${Math.min(...R.map((r) => r.lightRminusG_min)).toFixed(2)})`);
  console.log(`        정책 종방향(마지막 0.5초) ${mean(R.map((r) => r.accelCmd_last)).toFixed(2)} · 전문가 ${mean(R.map((r) => r.expertAccel_last)).toFixed(2)} · L3 후보 ${mean(R.map((r) => r.candAccel_last)).toFixed(2)} | 황색 이후 정책 ${mean(R.map((r) => r.accelCmd_afterOnset)).toFixed(2)} · 전문가 ${mean(R.map((r) => r.expertAccel_afterOnset)).toFixed(2)} · L3 후보 ${mean(R.map((r) => r.candAccel_afterOnset)).toFixed(2)} · 전문가 레이블 '가속(>0)' ${f((r) => r.expertAccel_last > 0)}건`);
  const D = out.depart[g] || [], c = {}; for (const d of D) c[d.ctx] = (c[d.ctx] || 0) + 1;
  console.log(`[이탈] ${g}: ${D.length}건 ${JSON.stringify(c)} · 장애물 접근 중 ${D.filter((d) => d.obstacleAhead).length} · 조향 |정책−전문가| ${mean(D.map((d) => d.steerVsExpert)).toFixed(3)} · |정책−L3후보| ${mean(D.map((d) => d.steerVsCand)).toFixed(3)}`);
  const S = out.stall[g] || [], sc = {}; for (const s of S) { const k = s.ctx.split(' (')[0]; sc[k] = (sc[k] || 0) + 1; }
  console.log(`[정체] ${g}: ${S.length}건 ${JSON.stringify(sc)} · 정책 종방향 ${mean(S.map((s) => s.accelCmd))?.toFixed(2)} · 전문가 ${mean(S.map((s) => s.expertAccel))?.toFixed(2)} · L3 후보 ${mean(S.map((s) => s.candAccel))?.toFixed(2)}`);
  for (const lv of [2, 3, 5]) { const d = out.drive[g][lv]; console.log(`[주행] ${g} L${lv}: 에피소드 ${d.n} · 평균 속도 ${(d.dist / d.time * 3.6).toFixed(1)}km/h · 평균 시간 ${(d.time / d.n).toFixed(1)}s · 평균 거리 ${(d.dist / d.n).toFixed(0)}m · 급제동 ${(d.hb / d.n).toFixed(2)}/분 · 정지 ${(d.stop / d.n).toFixed(1)}s · 완주 ${d.ok} 충돌 ${d.col} 이탈 ${d.dep}(장애물 근접 ${d.depObst}) 정체 ${d.stall} 신호 ${d.red}`); }
}
