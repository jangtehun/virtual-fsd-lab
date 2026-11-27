// 모델 파일들을 공통 블라인드 조건(evalSuite)으로 평가해 JSON 저장
//  node scripts/eval-suite.mjs <출력.json> <모델1.json> [모델2.json ...]
import fs from 'node:fs';
import { ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { evalSuite, fmtRow, LEVEL_NAME } from './lib/evalSuite.mjs';
const [out, ...files] = process.argv.slice(2), res = {};
for (const f of files) {
  const m = JSON.parse(fs.readFileSync(f, 'utf8'));
  res[f] = { eval: evalSuite(policyFromJSON(m), ObsNorm.fromJSON(m.obsNorm), [3, 5, 1, 2], 50), val: evalSuite(policyFromJSON(m), ObsNorm.fromJSON(m.obsNorm), [3, 5], 20, 500000) };
  for (const lv of [3, 5, 1, 2]) console.log(`${f} ${LEVEL_NAME[lv]}: ${fmtRow(res[f].eval[lv])}`);
}
fs.writeFileSync(out, JSON.stringify(res, null, 1));
