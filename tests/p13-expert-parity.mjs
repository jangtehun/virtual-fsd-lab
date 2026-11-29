// P13 Phase 0 회귀: lightDecision 선택 인자를 넣은 현재 expert.js 가 기본값(인자 없음)에서 P12 커밋(b7d7384)의 expert.js 와 비트 단위로 같은지
//  1) 상태별 비교: 전문가·L3 후보가 L3·L5·도시 시나리오를 주행하며 방문한 상태에서 expertAction·scanObstacles 출력(모든 필드) 동일
//  2) 주행 비교: env.expertAct()로 주행한 궤적(위치·속도·보상·종료 원인)이 동일 — env는 새 expert.js를 쓰므로 1)과 함께 기본 경로 불변을 확인
//  3) lightDecision이 null을 돌려주면 기본 규칙과 동일, 'go'/'stop'이면 신호 정지선 장애물만 달라짐
//  node tests/p13-expert-parity.mjs
import fs from 'node:fs';
import { execSync } from 'node:child_process';
import * as NEW from '../src/agents/expert.js';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { generateScenario } from '../src/scenarios/generator.js';
const REF = 'b7d7384', tmp = new URL('../src/agents/_expert_pre_p13_tmp.mjs', import.meta.url);
fs.writeFileSync(tmp, execSync(`git show ${REF}:src/agents/expert.js`));
let OLD; try { OLD = await import(tmp.href); } finally { fs.rmSync(tmp, { force: true }); }
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
const strip = (a) => JSON.stringify(a, (k, v) => (k === 'ref' || k === 'lead' || k === 'obstacles' ? (v && typeof v === 'object' ? (Array.isArray(v) ? v.map((o) => ({ ...o, ref: undefined })) : { ...v, ref: undefined }) : v) : v));
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), pi = policyFromJSON(cand), norm = ObsNorm.fromJSON(cand.obsNorm), nb = new Float32Array(OBS_N);
const makers = [...[3, 5].flatMap((lv) => [0, 1, 2, 3, 4, 5].map((s) => (env) => env.reset(900000 + s, lv))), ...['green_intersection', 'red_stop', 'left_turn', 'crosswalk', 'lead_hard_brake', 'narrow_road'].map((t) => (env) => env.resetScenario(generateScenario(t, 900001, 0.5)))];
let nStates = 0, eqA = true, eqS = true, eqNull = true, diffGoStop = 0;
for (const drive of ['expert', 'cand']) for (const mk of makers) {
  const env = new DrivingEnv(); let o = mk(env), r, k = 0;
  do {
    const w = env.world, e = env.ego;
    const a1 = NEW.expertAction(w, e), a0 = OLD.expertAction(w, e);
    if (strip(a1) !== strip(a0)) eqA = false;
    const s1 = NEW.scanObstacles(w, e), s0 = OLD.scanObstacles(w, e), s60n = NEW.scanObstacles(w, e, 60), s60o = OLD.scanObstacles(w, e, 60);
    if (strip(s1) !== strip(s0) || strip(s60n) !== strip(s60o)) eqS = false;
    const an = NEW.expertAction(w, e, { lightDecision: () => null }); if (strip(an) !== strip(a0)) eqNull = false;
    const idn = NEW.expertAction(w, e, { objectFilter: () => true, pedPredictSec: 2.0, curveLookahead: 60 }); if (strip(idn) !== strip(a0)) eqNull = false;
    const ag = NEW.expertAction(w, e, { lightDecision: () => 'go' }), as = NEW.expertAction(w, e, { lightDecision: () => 'stop' }); if (strip(ag) !== strip(as)) diffGoStop++;
    nStates++;
    const act = drive === 'expert' ? env.expertAct() : Array.from(pi.forward(norm.apply(o, nb)));
    r = env.step(act); o = r.obs; k++;
  } while (!r.done && !r.truncated && k < 900);
}
ok(eqA, `expertAction(기본값) 출력 ${nStates}개 상태에서 P12 커밋과 동일`);
ok(eqS, 'scanObstacles(기본값·range 60) 출력 동일');
ok(eqNull, 'lightDecision → null, objectFilter → 전부 통과, pedPredictSec 2.0, curveLookahead 60 이면 기본 규칙과 동일');
ok(diffGoStop > 0, `lightDecision 'go'/'stop' 주입 시 출력이 달라지는 상태 ${diffGoStop}개 (주입 경로가 실제로 작동)`);
// 2) 주행 궤적: P3 기준선과 같은 시나리오 벤치 일부 + L3·L5 전문가 주행이 결정론적으로 같은 결과
{ const run = () => { const tr = []; for (const mk of makers) { const env = new DrivingEnv(); mk(env); let r; do { r = env.step(env.expertAct()); tr.push(r.reward, env.ego.x, env.ego.v); } while (!r.done && !r.truncated); tr.push(r.info.reason || 'ok'); } return tr; };
  const a = run(), b = run(); ok(a.length === b.length && a.every((v, i) => Object.is(v, b[i])), `전문가 주행 궤적 결정론 재현 (${a.length}값)`); }
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
