// P10 통계 재계산 — 저장된 평가 캐시(experiments/oss/P9-final/stats-cache.json)의 도로별 완주 결과만 사용 (모델 재평가·학습 없음)
//  1) 시드 단위 레벨별 IQM·전체 IQM + 계층 부트스트랩 CI(시드 → 도로)   2) 기존 P9 방식(시드×평가 블록 5개를 런으로) 결과와 나란히
//  3) 같은 도로 짝지은 비교(대 L3 후보, M 대 N)   4) 학습 시드 간 도로별 결과 상관   5) 시드 범위 구조 검사
//  node scripts/p10/recompute-stats.mjs [출력.json]
import fs from 'node:fs';
import { levelIQM, hierarchicalBootstrap, pairedRoadDiff, runCorrelation, seedRangeCheck } from '../lib/rlstats-ext.mjs';
import { SEED_RANGES } from '../lib/instrument.mjs';
const OUT = process.argv[2] || 'experiments/oss/P10/stats-recomputed.json';
const cache = JSON.parse(fs.readFileSync('experiments/oss/P9-final/stats-cache.json', 'utf8')), old = JSON.parse(fs.readFileSync('experiments/oss/P9-final/stats.json', 'utf8'));
const LV = [2, 3, 5];
const G = { champion: [/ppo-champion/], l3cand: [/ppo-l3-candidate/], h256: [/h256\/seed\d\/ppo\.json/], h256_ppo0: [/control-ppo0/], B: [/P5\/B-/], C: [/P5\/C-/], D: [/P5\/D-/], E: [/P5\/E-/], F: [/P6\/F-/], G: [/P6\/G-/], H: [/P6\/H-/], S: [/P6\/S-/], K: [/P9\/K-seed/], K0: [/P9\/K0\//], L: [/P9\/L-/], M: [/P9-verify\/M-/], N: [/P9-final\/N-/] };
const groups = Object.fromEntries(Object.entries(G).map(([g, re]) => [g, Object.entries(cache).filter(([f]) => re.some((r) => r.test(f))).map(([f, v]) => ({ id: f, outcomes: Object.fromEntries(LV.map((lv) => [lv, v[lv].outcomes])) }))]));
const out = { source: 'experiments/oss/P9-final/stats-cache.json', score: 'completion (0/1 per road, eval seeds 900000..900049)', levels: LV, seedRanges: seedRangeCheck(SEED_RANGES), groups: {}, paired: {} };
const fmt = (x) => (100 * x).toFixed(1);
console.log('| 그룹 | 시드 | L2 IQM | L3 IQM | L5 IQM | 전체 IQM [계층 95% CI] | (P9 방식 IQM [CI]) | 런 간 도로 상관 (p) |');
for (const [g, runs] of Object.entries(groups)) {
  if (!runs.length) continue;
  const iq = levelIQM(runs), hb = hierarchicalBootstrap(runs, (rs, idx) => { const v = levelIQM(rs, idx); return { overall: v.overall, L2: v.perLevel[2], L3: v.perLevel[3], L5: v.perLevel[5] }; }, { reps: 4000 });
  const rc = runs.length > 1 ? runCorrelation(runs, { perms: 300 }) : null, o = old.groups[g];
  out.groups[g] = { nSeeds: runs.length, files: runs.map((r) => r.id), iqm: iq, hierCI: hb, runCorrelation: rc, p9Method: o ? { runs: o.runs, iqm: o.iqm } : null };
  console.log(`| ${g} | ${runs.length} | ${fmt(iq.perLevel[2])} | ${fmt(iq.perLevel[3])} | ${fmt(iq.perLevel[5])} | ${fmt(iq.overall)} [${fmt(hb.overall.ci[0])}, ${fmt(hb.overall.ci[1])}] | ${o ? `${fmt(o.iqm.point)} [${fmt(o.iqm.lo)}, ${fmt(o.iqm.hi)}] (런 ${o.runs})` : '-'} | ${rc ? `${rc.meanPairCorr.toFixed(2)} (${rc.pValue.toFixed(3)})` : '-'} |`);
}
console.log('\n| 비교 (A − B) | 전체 평균 차 | 도로 CI | 시드+도로 CI | A 우세 도로 | B 우세 도로 | 부호 검정 p | L3 차 [도로 CI] |');
for (const [a, b] of [['M', 'l3cand'], ['N', 'l3cand'], ['M', 'N'], ['K', 'l3cand'], ['L', 'l3cand'], ['M', 'L'], ['H', 'l3cand'], ['l3cand', 'champion']]) {
  if (!groups[a].length || !groups[b].length) continue;
  const p = pairedRoadDiff(groups[a], groups[b], { reps: 4000 }); out.paired[`${a}-${b}`] = p;
  console.log(`| ${a} − ${b} | ${fmt(p.overall.meanDiff)} | [${fmt(p.overall.roadCI[0])}, ${fmt(p.overall.roadCI[1])}] | [${fmt(p.overall.seedAndRoadCI[0])}, ${fmt(p.overall.seedAndRoadCI[1])}] | ${p.overall.roadsAbetter} | ${p.overall.roadsBbetter} | ${p.overall.signTestP.toFixed(3)} | ${fmt(p.perLevel[3].meanDiff)} [${fmt(p.perLevel[3].roadCI[0])}, ${fmt(p.perLevel[3].roadCI[1])}] |`);
}
fs.mkdirSync('experiments/oss/P10', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(out, null, 1));
