// P11 정체 최초 원인 재분류 — stall-sequence.json(재주행 결과)만 읽는다.
//  1차 분류(stall-sequence.mjs)는 "관측 그룹 하나를 정상화하면 가속으로 바뀜"을 C로 셌으나, 특이도 대조(정당한 제동 시작 시점)에서
//  lidar·light·speed 그룹은 정당한 제동도 같은 비율로 뒤집어 판별력이 없음이 확인됨 → C를 특이적 그룹(radar)과 '전문가가 아무 장애물에도 반응하지 않음'으로 좁힌다.
//  규칙(우선순위):
//   A : 제동 시작 전 10초 안 |차선 오차| > 0.5m 발생·제동 시작까지 미복구(|e| < 0.2 회복 없음), 또는 제동 시작 시점 |차선 오차| > 0.5m
//       (차선 오차 = 가장 가까운 차선 중심까지 — env의 이탈 판정과 같은 정의. 옆 차선으로 넘어가면 0을 지나므로 '복구'로 보일 수 있어 시점 조건을 함께 씀)
//   C : A 아님 · radar 정상화 시 가속 전환 · 제동 시작 시점 전문가 이유가 순항/곡선/회전(장애물 반응 아님) · 경로상 앞 물체 없음(≥20m)
//       → 실재하지 않는(경로 밖) 레이더 표적에 정책이 제동
//   B : A·C 아님 · 제동 시작 시점 전문가 가속(>0.1) 또는 제동 시작 후 1초간 (전문가 − 정책) 종방향 평균 > 0.3  → 과잉 제동(맥락별 하위 분류)
//   미확인 : 제동 시작이 창 밖 · 또는 제동 초기에는 전문가와 비슷하게 감속(차이 ≤ 0.3)하고 차이는 나중(미출발)에 생김
//  node scripts/p11/stall-classify.mjs
import fs from 'node:fs';
const S = JSON.parse(fs.readFileSync('experiments/oss/P11/stall-sequence.json', 'utf8'));
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const out = [];
for (const c of S.cases) {
  const tb = c.times.brake, early = c.series.filter((p) => p[0] >= tb - 1e-6 && p[0] <= tb + 1.0), earlyGap = mean(early.map((p) => p[6] - p[5]));
  const ab = c.atBrake, obstacleReason = ['hazard', 'pedestrian', 'follow', 'emergency', 'red light', 'yield'].includes(ab.expertReason);
  let cls, sub;
  if (c.cls === 'unknown' && /창 밖/.test(c.why)) { cls = 'unknown'; sub = 'censored'; }
  else if (c.cls === 'A' || (ab.le !== null && Math.abs(ab.le) > 0.5)) { cls = 'A'; sub = (c.cls === 'A' ? '' : 'offCenterAtBrake:') + (obstacleReason ? `lane+${ab.expertReason}` : 'lane'); }
  else if (c.counterfactual.flips.includes('radar') && !obstacleReason && (ab.lead === null || ab.lead >= 20)) { cls = 'C'; sub = 'radar_phantom'; }
  else if (ab.expertAccel > 0.1 || (earlyGap !== null && earlyGap > 0.3)) { cls = 'B'; sub = ab.expertReason; }
  else { cls = 'unknown'; sub = c.times['expertGap>0.3'] !== undefined ? 'matched_then_no_restart' : 'no_divergence'; }
  out.push({ ...c, cls1: c.cls, cls, sub, earlyGap: earlyGap === null ? null : Math.round(earlyGap * 1000) / 1000 });
}
const tab = (X, f) => X.reduce((o, a) => { const k = f(a); o[k] = (o[k] || 0) + 1; return o; }, {});
const summary = { n: out.length, all: tab(out, (c) => c.cls), M: tab(out.filter((c) => c.group === 'M'), (c) => c.cls), N: tab(out.filter((c) => c.group === 'N'), (c) => c.cls), sub: tab(out, (c) => `${c.cls}:${c.sub}`), cls1ToCls: tab(out, (c) => `${c.cls1}→${c.cls}`) };
// 대표 사례: 분류별로 (전문가−정책) 초기 차이가 가장 큰 사례
const reps = {}; for (const k of ['A', 'B', 'C', 'unknown']) { const X = out.filter((c) => c.cls === k).sort((a, b) => (b.earlyGap ?? -9) - (a.earlyGap ?? -9)); if (X.length) reps[k] = X.slice(0, 2).map((c) => ({ model: c.model, level: c.level, seed: c.seed, sub: c.sub, why: c.why, order: c.order, times: c.times, atBrake: c.atBrake, earlyGap: c.earlyGap, flips: c.counterfactual.flips, anomalies: c.anomalies.slice(0, 3), maxLaneErr10sBeforeBrake: c.maxLaneErr10sBeforeBrake })); }
// 정책·전문가 행동 차이 (분류별)
const diff = {}; for (const k of ['A', 'B', 'C', 'unknown']) { const X = out.filter((c) => c.cls === k); if (!X.length) continue; diff[k] = { n: X.length, policyAccelAtBrake: mean(X.map((c) => c.atBrake.policyAccel)), expertAccelAtBrake: mean(X.map((c) => c.atBrake.expertAccel)), earlyGap: mean(X.filter((c) => c.earlyGap !== null).map((c) => c.earlyGap)), steerGapAtBrake: mean(X.map((c) => Math.abs(c.atBrake.policySteer - c.atBrake.expertSteer))), vAtBrake: mean(X.map((c) => c.atBrake.v)), brakeToStallSec: mean(X.map((c) => -c.times.brake)) }; }
const res = { rules: '스크립트 머리말', specificity: S.specificity, summary, behaviorDiff: diff, representatives: reps, cases: out.map(({ series, ...c }) => c) };
fs.writeFileSync('experiments/oss/P11/stall-classification.json', JSON.stringify(res, null, 1));
console.log(JSON.stringify({ summary, behaviorDiff: diff }, null, 1));
