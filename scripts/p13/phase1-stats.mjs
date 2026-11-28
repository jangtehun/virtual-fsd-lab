// P13 Phase 1 판정 통계 (사전 등록 P13_PREREG.md §4 그대로) — 저장된 도로별 재평가 결과만 읽는다
//  node scripts/p13/phase1-stats.mjs <대조.json> <처리.json> [출력.json]
//  1차: 도로별 적신호 위반 종료(0/1), L3·L5 — 처리 − 대조 같은 도로 짝 비교, 시드+도로 95% CI: 상한 < 0 개선 · 하한 > 0 악화 · 그 외 결론 불가
//  비열등(마진 8%p): L2 완주·L3/L5 완주 CI 하한 > −0.08, L3/L5 충돌·이탈(departure+offroad) 종료 CI 상한 < +0.08
import fs from 'node:fs';
import { pairedRoadDiff, levelIQM, hierarchicalBootstrap } from '../lib/rlstats-ext.mjs';
const [cf, tf, out = 'experiments/oss/P13/phase1/stats.json'] = process.argv.slice(2);
const C = JSON.parse(fs.readFileSync(cf, 'utf8')), T = JSON.parse(fs.readFileSync(tf, 'utf8')), MARGIN = 0.08, REPS = 10000;
const runs = (R, levels, f) => Object.entries(R.models).map(([id, m]) => ({ id, outcomes: Object.fromEntries(levels.map((lv) => [lv, m.levels[lv].reasonsByRoad.map((r) => (f(r) ? 1 : 0))])) }));
const M = {
  red: { levels: [3, 5], f: (r) => r === 'redlight' },
  completionL2: { levels: [2], f: (r) => r === null },
  completionL35: { levels: [3, 5], f: (r) => r === null },
  collisionL35: { levels: [3, 5], f: (r) => r === 'collision' },
  departureL35: { levels: [3, 5], f: (r) => r === 'departure' || r === 'offroad' },
  stallL35: { levels: [3, 5], f: (r) => r === 'stall' },
};
const res = { prereg: 'experiments/oss/P13_PREREG.md (a6102b1)', control: Object.keys(C.models), treatment: Object.keys(T.models), margin: MARGIN, metrics: {}, rates: {} };
for (const [k, m] of Object.entries(M)) {
  const a = runs(T, m.levels, m.f), b = runs(C, m.levels, m.f), p = pairedRoadDiff(a, b, { reps: REPS, seed: 13 });
  res.metrics[k] = { treatMinusControl: p.overall.meanDiff, roadCI: p.overall.roadCI, seedAndRoadCI: p.overall.seedAndRoadCI, perLevel: Object.fromEntries(Object.entries(p.perLevel).map(([lv, v]) => [lv, { diff: v.meanDiff, roadCI: v.roadCI }])) };
  const rate = (R) => R.reduce((s, r) => s + m.levels.reduce((t, lv) => t + r.outcomes[lv].reduce((x, y) => x + y, 0), 0), 0) / (R.length * m.levels.length * 50);
  res.rates[k] = { control: rate(b), treatment: rate(a) };
}
const ci = (k) => res.metrics[k].seedAndRoadCI;
const primary = ci('red')[1] < 0 ? 'improved' : ci('red')[0] > 0 ? 'worse' : 'inconclusive';
const nonInf = { completionL2: ci('completionL2')[0] > -MARGIN, completionL35: ci('completionL35')[0] > -MARGIN, collisionL35: ci('collisionL35')[1] < MARGIN, departureL35: ci('departureL35')[1] < MARGIN };
res.verdict = { primary, nonInferiority: nonInf, nonInferiorityAll: Object.values(nonInf).every(Boolean) };
// 보조: 레벨별 IQM(완주) + 계층 부트스트랩
for (const [g, R] of [['control', C], ['treatment', T]]) { const r = runs(R, [2, 3, 5], (x) => x === null); res[`iqm_${g}`] = { point: levelIQM(r), ci: hierarchicalBootstrap(r, (rs, idx) => { const v = levelIQM(rs, idx); return { L2: v.perLevel[2], L3: v.perLevel[3], L5: v.perLevel[5] }; }, { reps: 4000 }) }; }
fs.writeFileSync(out, JSON.stringify(res, null, 1));
const f = (x) => (x * 100).toFixed(1);
console.log('| 지표 | 대조 | 처리 | 처리−대조 | 시드+도로 95% CI |'); console.log('|---|---|---|---|---|');
for (const k of Object.keys(M)) console.log(`| ${k} | ${f(res.rates[k].control)}% | ${f(res.rates[k].treatment)}% | ${f(res.metrics[k].treatMinusControl)}%p | [${f(ci(k)[0])}, ${f(ci(k)[1])}] |`);
console.log('판정:', JSON.stringify(res.verdict));
