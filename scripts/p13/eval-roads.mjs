// P13 Phase 1: 도로별 종료 원인 재평가 (저장 모델 결정론 추론 — 학습 없음). evalSuite.evalLevel과 같은 루프(레벨마다 환경 하나 재사용)
//  node scripts/p13/eval-roads.mjs <출력.json> <이름=모델.json> ...
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { summarize, EVAL_BASE } from '../lib/evalSuite.mjs';
const [out, ...specs] = process.argv.slice(2), LEVELS = [2, 3, 5], N = 50, res = { seeds: [EVAL_BASE, EVAL_BASE + N - 1], levels: LEVELS, models: {} };
for (const sp of specs) {
  const [name, file] = sp.split('='), m = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N), R = (res.models[name] = { file, levels: {} });
  for (const lv of LEVELS) {
    const env = new DrivingEnv(), eps = [];
    for (let s = 0; s < N; s++) { let o = env.reset(EVAL_BASE + s, lv), r; do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated); const mm = env.summary(); eps.push({ seed: EVAL_BASE + s, reason: r.info.reason || null, dist: mm.dist, time: mm.time, laneErr: mm.laneErr, signals: mm.signals, turns: mm.turns, turnMiss: mm.turnMiss, arrivals: mm.arrivals }); }
    const sm = summarize(eps, lv); R.levels[lv] = { reasonsByRoad: eps.map((e) => e.reason), summary: sm };
  }
  console.log(name, LEVELS.map((lv) => `L${lv} 완주 ${R.levels[lv].summary.completion} 적신호 ${R.levels[lv].summary.redViol}`).join(' · '));
}
fs.writeFileSync(out, JSON.stringify(res, null, 1));
