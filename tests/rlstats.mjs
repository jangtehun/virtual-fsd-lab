// rlstats ↔ rliable 교차 검증: node tests/rlstats.mjs [rliable 결과 JSON]
//  같은 입력(tests/fixtures/rlstats-input.json)으로 JS 결과를 계산하고, 개발 환경에서 rliable(Python)이 계산한 결과 파일과 비교
//  점 추정값(IQM·평균·중앙값·개선 확률·성능 프로필)은 정확히 일치해야 하고, 부트스트랩 CI는 난수가 달라 허용 오차 내 일치
import fs from 'node:fs';
import { aggregate, stratifiedBootstrapCI, probabilityOfImprovement, poiCI, performanceProfile } from '../scripts/lib/rlstats.mjs';
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
const inp = JSON.parse(fs.readFileSync('tests/fixtures/rlstats-input.json', 'utf8')), A = inp.A, B = inp.B, taus = inp.taus;
const js = {
  iqmA: aggregate.iqm(A), iqmB: aggregate.iqm(B), meanA: aggregate.mean(A), medianA: aggregate.median(A),
  poi: probabilityOfImprovement(A, B), profileA: performanceProfile(A, taus),
  ciIqmA: stratifiedBootstrapCI(A, aggregate.iqm, { reps: 50000, seed: 3 }), ciPoi: poiCI(A, B, { reps: 20000, seed: 3 }),
};
const refPath = process.argv[2] || 'tests/fixtures/rlstats-rliable.json';
if (!fs.existsSync(refPath)) { console.log('rliable 기준 결과 없음 — JS 결과만 출력', JSON.stringify(js)); process.exit(0); }
const ref = JSON.parse(fs.readFileSync(refPath, 'utf8')), close = (a, b, t) => Math.abs(a - b) <= t;
ok(close(js.iqmA, ref.iqmA, 1e-12) && close(js.iqmB, ref.iqmB, 1e-12), `IQM 일치 (JS ${js.iqmA.toFixed(6)} / rliable ${ref.iqmA.toFixed(6)})`);
ok(close(js.meanA, ref.meanA, 1e-12) && close(js.medianA, ref.medianA, 1e-12), '평균·중앙값 일치');
ok(close(js.poi, ref.poi, 1e-12), `개선 확률 일치 (JS ${js.poi.toFixed(6)} / rliable ${ref.poi.toFixed(6)})`);
ok(js.profileA.every((v, i) => close(v, ref.profileA[i], 1e-12)), '성능 프로필 일치');
ok(close(js.ciIqmA.lo, ref.ciIqmA[0], 0.01) && close(js.ciIqmA.hi, ref.ciIqmA[1], 0.01), `IQM 95% CI (부트스트랩, 허용 ±0.01): JS [${js.ciIqmA.lo.toFixed(3)}, ${js.ciIqmA.hi.toFixed(3)}] / rliable [${ref.ciIqmA.map((x) => x.toFixed(3)).join(', ')}]`);
ok(close(js.ciPoi.lo, ref.ciPoi[0], 0.02) && close(js.ciPoi.hi, ref.ciPoi[1], 0.02), `개선 확률 95% CI (허용 ±0.02): JS [${js.ciPoi.lo.toFixed(3)}, ${js.ciPoi.hi.toFixed(3)}] / rliable [${ref.ciPoi.map((x) => x.toFixed(3)).join(', ')}]`);
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
