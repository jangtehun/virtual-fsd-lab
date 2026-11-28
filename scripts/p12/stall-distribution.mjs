// P12 정체 사례의 시드·도로 분포와 편중 검정 (저장 결과만 읽음)
//  도로 = (레벨, 평가 시드). 귀무: 모델별·레벨별 정체 수를 유지한 채 그 레벨의 50개 도로에 균등 무작위 배치(모델마다 한 도로 최대 1회)
//  통계량: 정체가 난 도로 수(적을수록 편중) · 최다 도로 정체 수 · 상위 5개 도로 점유율
//  node scripts/p12/stall-distribution.mjs → experiments/oss/P12/stall-distribution.json
import fs from 'node:fs';
const P11 = JSON.parse(fs.readFileSync('experiments/oss/P11/stall-classification.json', 'utf8')), P12 = JSON.parse(fs.readFileSync('experiments/oss/P12/restart-analysis.json', 'utf8'));
let t = 12345; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
function analyze(cases, label) {
  const road = (c) => `L${c.level}-${c.seed}`, cnt = {}; for (const c of cases) cnt[road(c)] = (cnt[road(c)] || 0) + 1;
  const vals = Object.values(cnt).sort((a, b) => b - a), top5 = vals.slice(0, 5).reduce((a, b) => a + b, 0) / cases.length;
  const per = {}; for (const c of cases) { const k = `${c.model}|${c.level}`; per[k] = (per[k] || 0) + 1; }
  const null_ = { roads: [], max: [], top5: [] };
  for (let it = 0; it < 4000; it++) {
    const c2 = {}; for (const [k, n] of Object.entries(per)) { const lv = k.split('|')[1], pool = Array.from({ length: 50 }, (_, i) => i); for (let j = 0; j < n; j++) { const q = j + Math.floor(R() * (50 - j)); [pool[j], pool[q]] = [pool[q], pool[j]]; const key = `L${lv}-${pool[j]}`; c2[key] = (c2[key] || 0) + 1; } }
    const v2 = Object.values(c2).sort((a, b) => b - a); null_.roads.push(v2.length); null_.max.push(v2[0]); null_.top5.push(v2.slice(0, 5).reduce((a, b) => a + b, 0) / cases.length);
  }
  const p = (arr, obs, dir) => (arr.filter((x) => (dir < 0 ? x <= obs : x >= obs)).length + 1) / (arr.length + 1), mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const byModel = {}; for (const c of cases) byModel[c.model] = (byModel[c.model] || 0) + 1;
  const byLevel = {}; for (const c of cases) byLevel[c.level] = (byLevel[c.level] || 0) + 1;
  const res = { label, n: cases.length, distinctRoads: vals.length, maxPerRoad: vals[0], top5Share: +top5.toFixed(3), topRoads: Object.entries(cnt).sort((a, b) => b[1] - a[1]).slice(0, 10), byModel, byLevel,
    null: { distinctRoadsMean: +mean(null_.roads).toFixed(1), maxPerRoadMean: +mean(null_.max).toFixed(2), top5ShareMean: +mean(null_.top5).toFixed(3) },
    pValues: { fewerDistinctRoads: +p(null_.roads, vals.length, -1).toFixed(4), higherMax: +p(null_.max, vals[0], 1).toFixed(4), higherTop5: +p(null_.top5, top5, 1).toFixed(4) },
    roadsWithManyModels: Object.entries(cnt).filter(([, n]) => n >= 4).length };
  console.log(label, JSON.stringify({ ...res, topRoads: res.topRoads.slice(0, 5) }));
  return res;
}
const all = P11.cases, u64 = P12.targets.map((t) => ({ model: t.model, level: t.level, seed: t.seed - 900000 }));
const out = { all156: analyze(all.map((c) => ({ ...c, seed: c.seed - 900000 })), '정체 156'), unknown64: analyze(u64, '미확인 64'),
  hazardNotResolved32: analyze(P12.targets.filter((t) => t.cause === 'hazard_not_resolved').map((t) => ({ model: t.model, level: t.level, seed: t.seed - 900000 })), '전문가도 재출발 불가 32') };
fs.writeFileSync('experiments/oss/P12/stall-distribution.json', JSON.stringify(out, null, 1));
