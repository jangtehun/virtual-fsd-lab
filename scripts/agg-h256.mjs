// h256 실험 집계: 시드별 results.json + baselines.json → 평균 · 표준편차 · 최악 + 사전 등록 기준 판정
//  node scripts/agg-h256.mjs [experiments/h256]
import fs from 'node:fs';
import path from 'node:path';
const DIR = process.argv[2] || 'experiments/h256';
const seeds = fs.readdirSync(DIR).filter((d) => /^seed\d+$/.test(d) && fs.existsSync(path.join(DIR, d, 'results.json'))).sort();
const R = seeds.map((d) => JSON.parse(fs.readFileSync(path.join(DIR, d, 'results.json'), 'utf8')));
const base = JSON.parse(fs.readFileSync(path.join(DIR, 'baselines.json'), 'utf8'));
const champ = base['public/models/ppo-champion.json'].eval, cand = base['public/models/ppo-l3-candidate.json'].eval;
const LV = [3, 5, 1, 2], LN = { 3: 'L3 학습 도시', 5: 'L5 미학습 도시', 1: 'L1 코스', 2: 'L2 코스+NPC' };
// 지표: [키, 이름, 퍼센트?, 클수록 좋은가]
const MET = [['completion', '완주율', 1, 1], ['collisionRate', '충돌률', 1, 0], ['departureRate', '차선·도로 이탈률', 1, 0], ['redViolRate', '신호 위반율', 1, 0], ['avgSpeedKmh', '평균 속도(km/h)', 0, 1], ['arrivalRate', '목적지 도달률', 1, 1], ['laneErrCm', '차선 오차(cm)', 0, 0]];
const stat = (xs, better) => { const n = xs.length, m = xs.reduce((a, b) => a + b, 0) / n, sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, n - 1)); return { mean: m, sd, worst: better ? Math.min(...xs) : Math.max(...xs), all: xs }; };
const f = (x, pct) => (x === null || x === undefined || Number.isNaN(x) ? '-' : pct ? (x * 100).toFixed(1) + '%' : x.toFixed(1));

let md = `# h256 실험 결과 (${seeds.length}개 시드: ${seeds.join(', ')})\n\n평가: 블라인드 50시드(900000~900049) · 결정론 μ · 교관/전문가 조종 OFF · 같은 평가 함수(scripts/lib/evalSuite.mjs)\n표기: 평균 ± 표준편차 (최악 시드) [시드별 값]\n\n`;
const summary = { seeds, levels: {} };
for (const lv of LV) {
  md += `## ${LN[lv]}\n\n| 지표 | 기존 챔피언 | L3 후보 | PPO 0회 대조군 | **새 모델 (PPO)** |\n|---|---|---|---|---|\n`;
  summary.levels[lv] = {};
  for (const [k, name, pct, better] of MET) {
    if (lv < 3 && (k === 'arrivalRate' || k === 'redViolRate')) continue;
    const c = stat(R.map((r) => r.eval.control[lv][k] ?? NaN), better), p = stat(R.map((r) => r.eval.ppo[lv][k] ?? NaN), better);
    summary.levels[lv][k] = { champion: champ[lv][k], candidate: cand[lv][k], control: c, ppo: p };
    const cell = (s) => `${f(s.mean, pct)} ± ${f(s.sd, pct)} (최악 ${f(s.worst, pct)}) [${s.all.map((x) => f(x, pct)).join(', ')}]`;
    md += `| ${name} | ${f(champ[lv][k], pct)} | ${f(cand[lv][k], pct)} | ${cell(c)} | ${cell(p)} |\n`;
  }
  md += '\n';
}
// 학습 갱신 확인
md += `## 학습 갱신 확인\n\n| 시드 | BC+DAgger 가중치 변화(초기화 대비) | PPO 가중치 변화(대조군 대비) | PPO 탐침 행동 변화 \\|Δμ\\| | 학습·평가 시드 겹침 | 소요(분) |\n|---|---|---|---|---|---|\n`;
for (const r of R) md += `| ${r.seed} | ${r.weights.bcFromInit.toFixed(3)} | ${r.weights.ppoFromControl.toFixed(4)} | ${r.weights.ppoActionDelta.toFixed(4)} | ${r.seedOverlap} | ${r.minutes.toFixed(0)} |\n`;

// 사전 등록 기준 판정 (PLAN.md)
const pp = (lv, k) => R.map((r) => r.eval.ppo[lv][k]);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const C = [
  ['1. 모든 시드 L3 ≥ 10% · L5 ≥ 14%', pp(3, 'completion').every((x) => x >= 0.10) && pp(5, 'completion').every((x) => x >= 0.14)],
  ['2a. 평균 L3 ≥ 22% · L5 ≥ 20%', mean(pp(3, 'completion')) >= 0.22 && mean(pp(5, 'completion')) >= 0.20],
  ['2b. 최악 시드 ≥ 후보 − 6%p (L3 16% · L5 14%)', Math.min(...pp(3, 'completion')) >= 0.16 && Math.min(...pp(5, 'completion')) >= 0.14],
  ['3. 모든 시드 L1 ≥ 96% · L2 ≥ 88%', pp(1, 'completion').every((x) => x >= 0.96) && pp(2, 'completion').every((x) => x >= 0.88)],
  ['4a. 평균 충돌률 L3·L5 ≤ 25%', mean(pp(3, 'collisionRate')) <= 0.25 && mean(pp(5, 'collisionRate')) <= 0.25],
  ['4b. 평균 신호 위반율 ≤ 챔피언', mean(pp(3, 'redViolRate')) <= champ[3].redViolRate && mean(pp(5, 'redViolRate')) <= champ[5].redViolRate],
];
const pass = C.every(([, ok]) => ok);
md += `\n## 사전 등록 기준 판정 (experiments/h256/PLAN.md)\n\n${C.map(([k, ok]) => `- ${ok ? '✅' : '❌'} ${k}`).join('\n')}\n\n**판정: ${pass ? '통과 → 교체 후보' : '미통과 → 챔피언 유지(보류)'}**\n`;
// PPO 효과 (대조군 대비, 시드별 차이)
const d = (lv) => R.map((r) => r.eval.ppo[lv].completion - r.eval.control[lv].completion);
md += `\n## PPO 효과 (같은 시드의 대조군 대비 완주율 차이)\n\n${LV.map((lv) => `- ${LN[lv]}: ${d(lv).map((x) => (x >= 0 ? '+' : '') + (x * 100).toFixed(0) + '%p').join(', ')} (평균 ${(mean(d(lv)) * 100).toFixed(1)}%p)`).join('\n')}\n`;
// 검증 점수 (교체 시 시드 선택용)
const vs = R.map((r) => ({ seed: r.seed, score: r.val.ppo[3].completion + r.val.ppo[5].completion }));
md += `\n검증 시드(500000~) 점수 L3+L5 완주율: ${vs.map((v) => `seed${v.seed} ${(v.score * 100).toFixed(0)}`).join(' · ')}\n`;
summary.criteria = C.map(([k, ok]) => ({ k, ok })); summary.pass = pass; summary.val = vs;
fs.writeFileSync(path.join(DIR, 'SUMMARY.md'), md); fs.writeFileSync(path.join(DIR, 'summary.json'), JSON.stringify(summary, null, 1));
console.log(md);
