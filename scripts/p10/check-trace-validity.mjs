// P10 분석 주행의 유효성: 분석 스크립트가 다시 돌린 에피소드 결과(원인별 개수)가 저장된 평가 캐시와 같은지
//  node scripts/p10/check-trace-validity.mjs
import fs from 'node:fs';
const cache = JSON.parse(fs.readFileSync('experiments/oss/P9-final/stats-cache.json', 'utf8'));
const file = (n) => (n === 'cand' ? 'public/models/ppo-l3-candidate.json' : n[0] === 'M' ? `experiments/oss/P9-verify/M-seed${n.slice(1)}/model.json` : `experiments/oss/P9-final/N-seed${n.slice(1)}/model.json`);
const norm = (c) => JSON.stringify(Object.fromEntries(Object.entries(c).filter(([k]) => k !== 'ok').sort()));
const out = {};
for (const [src, get] of [['stall-analysis', (r, n) => r.models[n].reasons], ['red-label-audit', (r, n) => r.models[n].episodes]]) {
  const p = `experiments/oss/P10/${src}.json`; if (!fs.existsSync(p)) { out[src] = 'not_measured'; continue; }
  const r = JSON.parse(fs.readFileSync(p, 'utf8')); let ok = 0, bad = [];
  for (const n of Object.keys(r.models)) { if (n === 'expert') continue; const R = get(r, n); for (const lv of Object.keys(R)) { const c = cache[file(n)][lv]; if (norm(R[lv]) === norm(c.reasons) && (R[lv].ok || 0) === Math.round(c.completion * c.n)) ok++; else bad.push(`${n} L${lv}`); } }
  out[src] = { matched: ok, mismatched: bad };
}
fs.writeFileSync('experiments/oss/P10/trace-validity.json', JSON.stringify(out, null, 1)); console.log(JSON.stringify(out));
