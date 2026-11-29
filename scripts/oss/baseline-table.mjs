// 기준선 표 — 저장된 평가 로그에서만 읽는다(재평가 없음). 출처를 함께 기록
//  node scripts/oss/baseline-table.mjs → reports/oss_upgrade/data/baseline.json
import fs from 'node:fs';
const J = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const cache = J('experiments/oss/P9-final/stats-cache.json'), p13c = J('experiments/oss/P13/phase1/eval/control-M.json'), p13t = J('experiments/oss/P13/phase1/eval/treat.json');
const groups = {
  champion: { src: 'P9-final/stats-cache.json', sums: [cache['public/models/ppo-champion.json']] },
  l3cand: { src: 'P9-final/stats-cache.json', sums: [cache['public/models/ppo-l3-candidate.json']] },
  M: { src: 'P13/phase1/eval/control-M.json (= P9 캐시와 동일 확인)', sums: Object.values(p13c.models).map((m) => Object.fromEntries([2, 3, 5].map((lv) => [lv, m.levels[lv].summary]))) },
  N: { src: 'P9-final/stats-cache.json', sums: [4, 5, 6, 7, 8, 9].map((s) => cache[`experiments/oss/P9-final/N-seed${s}/model.json`]) },
  'M+R1(P13)': { src: 'P13/phase1/eval/treat.json', sums: Object.values(p13t.models).map((m) => Object.fromEntries([2, 3, 5].map((lv) => [lv, m.levels[lv].summary]))) },
};
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const out = { note: '평가 시드 900000~900049, 레벨별 50도로, 결정론 μ. 비율은 모델 평균(시드 여러 개면 시드 평균)', groups: {} };
for (const [g, { src, sums }] of Object.entries(groups)) {
  const row = { src, nModels: sums.length, levels: {} };
  for (const lv of [2, 3, 5]) {
    const S = sums.map((s) => s[lv]), r = (k) => mean(S.map((x) => (x.reasons[k] || 0) / x.n));
    row.levels[lv] = { completion: mean(S.map((x) => x.completion)), collision: mean(S.map((x) => x.collisionRate)), departure: mean(S.map((x) => x.departureRate)), redEnd: r('redlight'), redPerCrossing: mean(S.map((x) => x.redViolRate)), stall: r('stall'), wrongway: r('wrongway'), turnmiss: r('turnmiss'), laneErrCm: mean(S.map((x) => x.laneErrCm)), avgSpeedKmh: mean(S.map((x) => x.avgSpeedKmh)), completionMin: Math.min(...S.map((x) => x.completion)), completionMax: Math.max(...S.map((x) => x.completion)) };
  }
  out.groups[g] = row;
}
// 시나리오 벤치(위험 시나리오 12유형 × 10, 난이도 0.5)
const P3 = J('experiments/oss/P3-scenario-bench-baseline.json').models, B13 = J('experiments/oss/P13/phase1/eval/scenario-bench.json').models;
const tot = (R) => Object.values(R).reduce((a, r) => a + r.ok, 0);
out.scenarioBench = { expert: tot(P3.expert), champion: tot(P3['public/models/ppo-champion.json']), l3cand: tot(P3['public/models/ppo-l3-candidate.json']),
  M: [4, 5, 6, 7, 8, 9].map((s) => tot(B13[`experiments/oss/P9-verify/M-seed${s}/model.json`])), 'M+R1(P13)': [4, 5, 6, 7, 8, 9].map((s) => tot(B13[`experiments/oss/P13/phase1/treat/M-seed${s}/model.json`])), of: 120 };
// IQM·계층 CI (시드 → 도로)
const st10 = J('experiments/oss/P10/stats-recomputed.json'), st13 = J('experiments/oss/P13/phase1/stats.json');
out.iqm = { source: 'P10/stats-recomputed.json (시드 단위 IQM, 계층 부트스트랩) · P13/phase1/stats.json', champion: st10.groups.champion.hierCI, l3cand: st10.groups.l3cand.hierCI, M: st10.groups.M.hierCI, N: st10.groups.N.hierCI, 'M+R1(P13)': st13.iqm_treatment.ci };
fs.mkdirSync('reports/oss_upgrade/data', { recursive: true }); fs.writeFileSync('reports/oss_upgrade/data/baseline.json', JSON.stringify(out, null, 1));
const f = (x) => (x * 100).toFixed(1);
for (const lv of [2, 3, 5]) { console.log(`L${lv}`); for (const [g, r] of Object.entries(out.groups)) { const x = r.levels[lv]; console.log(`| ${g} | ${r.nModels} | ${f(x.completion)} (${f(x.completionMin)}~${f(x.completionMax)}) | ${f(x.collision)} | ${f(x.departure)} | ${f(x.redEnd)} | ${f(x.redPerCrossing)} | ${f(x.stall)} | ${f(x.wrongway)} | ${f(x.turnmiss)} | ${x.laneErrCm.toFixed(1)} | ${x.avgSpeedKmh.toFixed(1)} |`); } }
console.log(JSON.stringify(out.scenarioBench)); console.log(JSON.stringify(out.iqm, null, 0).slice(0, 1500));
