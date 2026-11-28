// P11 대조 사례(학생 적색 통과 · 같은 상태 전문가 안전) 행동 패턴 재계산 — yellow-physics.json만 읽음
//  yellow-physics.mjs의 1차 패턴은 정지선 '통과 후' 재가속까지 셌다(오분류). 여기서는 정지선 앞(d > 0) 구간만 본다.
//  패턴: stop_then_go(정지선 앞 v<0.5 후 출발) · brake_then_reaccelerate(정지선 앞에서 제동 >0.2 뒤 재가속 >0.1) · under_braking(제동했으나 정지선까지 감속 부족) · no_brake
//  전문가 반사실이 이탈로 끝난 사례는 '안전'이 아니므로 제외.
import fs from 'node:fs';
const r = JSON.parse(fs.readFileSync('experiments/oss/P11/yellow-physics.json', 'utf8'));
const D = r.contrastCases.filter((d) => d.expertCF.outcome !== 'end_departure');
const q = (a, p) => { a = a.filter((x) => x !== null && x !== undefined).sort((x, y) => x - y); return a.length ? +a[Math.floor(p * (a.length - 1))].toFixed(3) : null; };
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});
const rows = D.map((d) => {
  const pre = d.series.filter((x) => x.t >= 0 && x.d !== null && x.d > 0);
  const iB = pre.findIndex((x) => x.pa < -0.2), stopped = pre.some((x) => x.v < 0.5), reacc = iB >= 0 && pre.slice(iB).some((x) => x.pa > 0.1);
  const pattern = !pre.length ? 'no_data' : stopped ? 'stop_then_go' : reacc ? 'brake_then_reaccelerate' : iB >= 0 ? 'under_braking' : 'no_brake';
  const last = pre[pre.length - 1] || null, v0 = d.v, vLine = last ? last.v : null;
  // 정지에 필요한 평균 감속(황색 첫 결정 기준) 대비 정책이 실제 낸 감속
  const reqDecel = v0 * v0 / (2 * Math.max(0.1, d.d)), dt = last ? Math.max(0.05, last.t) : null, achieved = last && dt ? (v0 - vLine) / dt : null;
  return { model: d.model, level: d.level, seed: d.seed, physical: d.physical, expertDecision: d.expertDecision, v0, d0: d.d, yRem: d.yRem, pattern, vAtLine: vLine, reqDecel: +reqDecel.toFixed(2), achievedDecel: achieved === null ? null : +achieved.toFixed(2),
    policyAccelPre: pre.length ? +mean(pre.map((x) => x.pa)).toFixed(3) : null, expertLabelPre: pre.length ? +mean(pre.map((x) => x.ea)).toFixed(3) : null, lightObsYellowPre: pre.length ? +mean(pre.map((x) => x.lightObs[2])).toFixed(3) : null, lightObsRedPre: pre.length ? +mean(pre.map((x) => x.lightObs[0])).toFixed(3) : null, expertCF: d.expertCF.outcome, expertStopGap: d.expertCF.stopGap ?? null };
});
const out = { n: rows.length, excludedExpertDeparture: r.contrastCases.length - rows.length, byPattern: tab(rows, (x) => x.pattern), byPhysical: tab(rows, (x) => x.physical), byExpertDecision: tab(rows, (x) => x.expertDecision), byModel: tab(rows, (x) => (x.model === 'cand' ? 'cand' : x.model[0])),
  vAtLine: { p10: q(rows.map((x) => x.vAtLine), 0.1), p50: q(rows.map((x) => x.vAtLine), 0.5), p90: q(rows.map((x) => x.vAtLine), 0.9) }, v0: q(rows.map((x) => x.v0), 0.5), d0: q(rows.map((x) => x.d0), 0.5),
  reqDecel: { p50: q(rows.map((x) => x.reqDecel), 0.5) }, achievedDecel: { p50: q(rows.map((x) => x.achievedDecel), 0.5) }, policyAccelPre: q(rows.map((x) => x.policyAccelPre), 0.5), expertLabelPre: q(rows.map((x) => x.expertLabelPre), 0.5),
  physicalByPattern: Object.fromEntries(Object.entries(tab(rows, (x) => x.pattern)).map(([p]) => [p, tab(rows.filter((x) => x.pattern === p), (x) => x.physical)])), rows };
fs.writeFileSync('experiments/oss/P11/yellow-contrast-patterns.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify({ ...out, rows: undefined }, null, 1));
