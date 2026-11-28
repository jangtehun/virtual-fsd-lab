// P10 통계 보강 검증: node tests/rlstats-ext.mjs  (합성 데이터)
import { levelIQM, hierarchicalBootstrap, pairedRoadDiff, signTest, seedRangeCheck, runCorrelation } from '../scripts/lib/rlstats-ext.mjs';
import { trimMean } from '../scripts/lib/rlstats.mjs';
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
let t = 3; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const mk = (p, n = 50, hard = null) => ({ 2: Array.from({ length: n }, (_, i) => +((hard ? hard[i] * 0.5 : 0) + R() < p)), 3: Array.from({ length: n }, (_, i) => +((hard ? hard[i] * 0.5 : 0) + R() < p * 0.5)) });
// 1) IQM: 시드 8개 → 레벨별 25% 절사 = rlstats.trimMean과 같음
{ const runs = Array.from({ length: 8 }, (_, k) => ({ id: k, outcomes: mk(0.3 + 0.05 * k) })), iq = levelIQM(runs);
  const s2 = runs.map((r) => r.outcomes[2].reduce((a, b) => a + b) / 50);
  ok(Math.abs(iq.perLevel[2] - trimMean(s2)) < 1e-12, `레벨별 IQM = trimMean(시드 점수) (${iq.perLevel[2].toFixed(3)})`);
  ok(iq.overall >= 0 && iq.overall <= 1 && typeof iq.meanOverLevels === 'number', `전체 IQM ${iq.overall.toFixed(3)} · 레벨 평균 ${iq.meanOverLevels.toFixed(3)}`); }
// 2) 부호 검정 정확값
ok(Math.abs(signTest(0, 5) - 0.0625) < 1e-12 && Math.abs(signTest(3, 3) - 1) < 1e-12 && Math.abs(signTest(1, 9) - 0.021484375) < 1e-12, '부호 검정 정확 p (0/5 → 0.0625, 1/9 → 0.0215)');
// 3) 짝지은 비교: 같은 도로 난이도 공유 시 짝 CI가 독립 CI보다 좁고, 효과 없음이면 0을 포함
{ const hard = Array.from({ length: 50 }, () => +(R() < 0.4)), A = Array.from({ length: 6 }, () => ({ outcomes: mk(0.5, 50, hard) })), B = Array.from({ length: 6 }, () => ({ outcomes: mk(0.5, 50, hard) }));
  const p = pairedRoadDiff(A, B, { reps: 2000 }); ok(p.overall.seedAndRoadCI[0] < 0 && p.overall.seedAndRoadCI[1] > 0, `효과 없음: 시드+도로 CI가 0 포함 [${p.overall.seedAndRoadCI.map((x) => x.toFixed(3))}]`);
  const C = Array.from({ length: 6 }, () => ({ outcomes: mk(0.8, 50, hard) })), q = pairedRoadDiff(C, B, { reps: 2000 });
  ok(q.overall.roadCI[0] > 0 && q.overall.seedAndRoadCI[0] > 0 && q.overall.signTestP < 0.01, `실제 차이: CI가 0 초과 [${q.overall.roadCI.map((x) => x.toFixed(3))}] · 부호 검정 p ${q.overall.signTestP.toExponential(1)}`);
  // 계층 부트스트랩: 시드 1개 그룹은 시드 재표집이 의미 없음 → 도로 재표집만으로 폭 결정; 결정론(같은 seed → 같은 결과)
  const h1 = hierarchicalBootstrap(A, (rs, idx) => levelIQM(rs, idx).overall, { reps: 1000 }), h2 = hierarchicalBootstrap(A, (rs, idx) => levelIQM(rs, idx).overall, { reps: 1000 });
  ok(h1.ci[0] === h2.ci[0] && h1.ci[0] <= h1.point && h1.point <= h1.ci[1], `계층 부트스트랩 결정론 · 점추정이 CI 안 (${h1.point.toFixed(3)} [${h1.ci.map((x) => x.toFixed(3))}])`);
  const hn = hierarchicalBootstrap(A, (rs, idx) => levelIQM(rs, idx).overall, { reps: 1000, resampleRoads: false });
  ok(hn.ci[1] - hn.ci[0] < h1.ci[1] - h1.ci[0], `도로 재표집을 빼면 CI가 좁아짐(도로 불확실성 반영 확인) ${(hn.ci[1] - hn.ci[0]).toFixed(3)} < ${(h1.ci[1] - h1.ci[0]).toFixed(3)}`);
  // 4) 시드 상관: 도로 난이도 공유 → 상관 유의, 독립 → 유의하지 않음
  const rc = runCorrelation(A, { perms: 200 }), ind = runCorrelation(Array.from({ length: 6 }, () => ({ outcomes: mk(0.5) })), { perms: 200 });
  ok(rc.pValue < 0.05 && ind.pValue > 0.05, `런 간 도로별 상관: 공유 난이도 ${rc.meanPairCorr.toFixed(3)} (p ${rc.pValue.toFixed(3)}) · 독립 ${ind.meanPairCorr.toFixed(3)} (p ${ind.pValue.toFixed(3)})`); }
// 5) 시드 범위 겹침
{ const r = seedRangeCheck({ train: [1, 800000], val: [500000, 500019], eval: [900000, 900049] });
  ok(r.find((x) => x.a === 'train' && x.b === 'val').overlapSeeds === 20 && r.find((x) => x.a === 'train' && x.b === 'eval').overlapSeeds === 0, '시드 범위 겹침: train∩val 20 · train∩eval 0'); }
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
