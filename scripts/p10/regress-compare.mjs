// P10 회귀 비교: 새로 실행한 평가 결과가 기준선과 같은지 (outcomes 필드는 기준선 작성 후 추가된 필드라 제외하고 비교)
//  node scripts/p10/regress-compare.mjs <새 eval-suite.json> <새 scenario-bench.json> [출력.json]
import fs from 'node:fs';
const [evNew, benchNew, out = 'experiments/oss/P10/regression.json'] = process.argv.slice(2);
const strip = (o) => JSON.parse(JSON.stringify(o, (k, v) => (k === 'outcomes' ? undefined : v)));
const res = { eval: {}, evalVsP9Cache: {}, bench: {} }, base = JSON.parse(fs.readFileSync('experiments/oss/P0-baseline.json', 'utf8')), cache = JSON.parse(fs.readFileSync('experiments/oss/P9-final/stats-cache.json', 'utf8'));
const E = JSON.parse(fs.readFileSync(evNew, 'utf8'));
for (const [f, v] of Object.entries(E)) {
  const b = base[f]; res.eval[f] = { evalIdentical: JSON.stringify(strip(v.eval)) === JSON.stringify(strip(b.eval)), valIdentical: JSON.stringify(strip(v.val)) === JSON.stringify(strip(b.val)) };
  if (cache[f]) res.evalVsP9Cache[f] = Object.fromEntries([2, 3, 5].map((lv) => [lv, JSON.stringify(v.eval[lv].outcomes) === JSON.stringify(cache[f][lv].outcomes) && JSON.stringify(strip(v.eval[lv])) === JSON.stringify(strip(cache[f][lv]))]));
}
const B = JSON.parse(fs.readFileSync(benchNew, 'utf8')), P3 = JSON.parse(fs.readFileSync('experiments/oss/P3-scenario-bench-baseline.json', 'utf8'));
for (const [m, r] of Object.entries(B.models)) res.bench[m] = JSON.stringify(r) === JSON.stringify(P3.models[m]);
res.allIdentical = Object.values(res.eval).every((x) => x.evalIdentical && x.valIdentical) && Object.values(res.evalVsP9Cache).every((x) => Object.values(x).every(Boolean)) && Object.values(res.bench).every(Boolean);
fs.writeFileSync(out, JSON.stringify(res, null, 1)); console.log(JSON.stringify(res, null, 1));
