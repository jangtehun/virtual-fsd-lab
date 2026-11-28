// ============================================================================
//  통계적 모델 비교 (오프라인, rliable 방식): node scripts/rl-eval.mjs <출력 접두사> --ref 기준그룹 --group 이름=모델1,모델2,... [--group ...] [--blocks 5] [--n 50] [--levels 2,3,5]
//   점수 행렬: 런 × 태스크. 태스크 = 레벨(기본 L2·L3·L5), 점수 = 완주율.
//   런 = (학습 시드 모델) × (평가 블록). 블라인드 평가 시드 900000~900049를 10개씩 5블록으로 나눠 독립 평가 단위로 사용
//   → 학습 시드가 1개인 기존 챔피언도 같은 정의로 비교 가능. 모든 그룹이 같은 평가 시드·같은 블록을 사용
//   지표: IQM(+95% 층화 부트스트랩 CI), 평균, 중앙값, 표준편차, 최악(런 평균의 최솟값), 기준 대비 개선 확률(+CI), 성능 프로필
// ============================================================================
import fs from 'node:fs';
import { ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { evalSuite } from './lib/evalSuite.mjs';
import { aggregate, stratifiedBootstrapCI, poiCI, performanceProfile, std, mean } from './lib/rlstats.mjs';
const a = process.argv.slice(2), out = a[0], opt = (k, d) => { const i = a.indexOf('--' + k); return i > 0 ? a[i + 1] : d; };
const groups = []; a.forEach((v, i) => { if (v === '--group') { const [name, list] = a[i + 1].split('='); groups.push({ name, files: list.split(',') }); } });
const REF = opt('ref', groups[0]?.name), BL = Number(opt('blocks', 5)), N = Number(opt('n', 50)), LV = opt('levels', '2,3,5').split(',').map(Number), TAUS = Array.from({ length: 11 }, (_, i) => i / 10);
const cache = fs.existsSync(out + '-cache.json') ? JSON.parse(fs.readFileSync(out + '-cache.json', 'utf8')) : {};
for (const g of groups) {
  g.runs = []; g.raw = {};
  for (const f of g.files) {
    if (!cache[f]) { const m = JSON.parse(fs.readFileSync(f, 'utf8')); const r = evalSuite(policyFromJSON(m), ObsNorm.fromJSON(m.obsNorm), LV, N); cache[f] = Object.fromEntries(LV.map((lv) => [lv, r[lv]])); fs.writeFileSync(out + '-cache.json', JSON.stringify(cache)); }
    g.raw[f] = cache[f];
    const per = N / BL;
    for (let b = 0; b < BL; b++) g.runs.push(LV.map((lv) => mean(cache[f][lv].outcomes.slice(b * per, (b + 1) * per))));
  }
}
const res = { levels: LV, blocks: BL, n: N, ref: REF, groups: {} }, ref = groups.find((g) => g.name === REF);
let md = `# 통계 비교 (rliable 방식, 런 = 학습 시드 × 평가 블록 ${BL}개, 태스크 = ${LV.map((l) => 'L' + l).join('·')}, 점수 = 완주율)\n\n| 그룹 | 모델 수 | 런 | IQM [95% CI] | 평균 | 중앙값 | 표준편차(런) | 최악 런 | 기준(${REF}) 대비 개선 확률 [95% CI] |\n|---|---|---|---|---|---|---|---|---|\n`;
for (const g of groups) {
  const S = g.runs, iq = stratifiedBootstrapCI(S, aggregate.iqm, { reps: 20000, seed: 7 }), runMeans = S.map((r) => mean(r));
  const poi = g === ref ? null : poiCI(S, ref.runs, { reps: 10000, seed: 7 });
  const perTask = Object.fromEntries(LV.map((lv, j) => { const xs = S.map((r) => r[j]); return ['L' + lv, { mean: mean(xs), std: std(xs), worst: Math.min(...xs) }]; }));
  res.groups[g.name] = { files: g.files, runs: S.length, iqm: iq, mean: aggregate.mean(S), median: aggregate.median(S), stdRuns: std(runMeans), worstRun: Math.min(...runMeans), poiVsRef: poi, profile: performanceProfile(S, TAUS), perTask, raw: g.raw };
  const f = (x) => (x * 100).toFixed(1) + '%';
  md += `| ${g.name} | ${g.files.length} | ${S.length} | ${f(iq.point)} [${f(iq.lo)}, ${f(iq.hi)}] | ${f(aggregate.mean(S))} | ${f(aggregate.median(S))} | ${f(std(runMeans))} | ${f(Math.min(...runMeans))} | ${poi ? `${poi.point.toFixed(2)} [${poi.lo.toFixed(2)}, ${poi.hi.toFixed(2)}]` : '-'} |\n`;
}
md += `\n## 태스크별 (런 평균 ± 표준편차, 최악)\n\n| 그룹 | ${LV.map((l) => 'L' + l).join(' | ')} |\n|---|${LV.map(() => '---').join('|')}|\n`;
for (const [n, G] of Object.entries(res.groups)) md += `| ${n} | ${LV.map((l) => { const t = G.perTask['L' + l]; return `${(t.mean * 100).toFixed(0)}% ± ${(t.std * 100).toFixed(0)} (최악 ${(t.worst * 100).toFixed(0)}%)`; }).join(' | ')} |\n`;
md += `\n## 성능 프로필 (점수 > τ인 런·태스크 비율)\n\n| 그룹 | ${TAUS.map((t) => 'τ=' + t.toFixed(1)).join(' | ')} |\n|---|${TAUS.map(() => '---').join('|')}|\n`;
for (const [n, G] of Object.entries(res.groups)) md += `| ${n} | ${G.profile.map((v) => v.toFixed(2)).join(' | ')} |\n`;
fs.writeFileSync(out + '.json', JSON.stringify(res, null, 1)); fs.writeFileSync(out + '.md', md); console.log(md);
