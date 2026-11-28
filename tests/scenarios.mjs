// 시나리오 생성기 점검: node tests/scenarios.mjs
//  1) 12개 유형 생성·검증 · JSON 왕복 · 같은 시드 = 같은 명세·같은 주행 · 다른 시드 = 다른 결과
//  2) 유형별 사건이 실제로 일어나는가 (신호 상태·회전·급정거·끼어들기·보행자·노이즈)
//  3) 전문가 기준선 완주율 (시나리오가 풀 수 있는 문제인지)
//  4) 난이도 단조성 · 미지원 파라미터 오류
import { DrivingEnv } from '../src/rl/env.js';
import { generateScenario, validateSpec, TYPE_IDS, SCENARIO_TYPES, quintic, buildScenarioWorld } from '../src/scenarios/generator.js';
import { nextSignal } from '../src/agents/expert.js';

let fail = 0;
const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
const hashRun = (spec, steps = 300, act = null) => {
  const env = new DrivingEnv(); env.resetScenario(spec); let h = 0;
  for (let t = 0; t < steps; t++) {
    const r = env.step(act ? act(t) : env.expertAct());
    for (const c of env.world.cars) h = (h * 31 + Math.round(c.x * 100) + Math.round(c.z * 100) * 7) | 0;
    if (r.done || r.truncated) break;
  }
  return h;
};

// 1) 생성 · 결정론
ok(TYPE_IDS.length === 12, `유형 12개: ${TYPE_IDS.join(', ')}`);
for (const type of TYPE_IDS) {
  const a = generateScenario(type, 42, 0.5), b = generateScenario(type, 42, 0.5), c = generateScenario(type, 43, 0.5);
  const errs = validateSpec(a), rt = JSON.parse(JSON.stringify(a));
  const h1 = hashRun(a), h2 = hashRun(rt), h3 = hashRun(c);
  ok(!errs.length && JSON.stringify(a) === JSON.stringify(b) && h1 === h2 && h1 !== h3, `${type}: 명세 유효 · 같은 시드 같은 명세 · JSON 왕복 후 같은 주행 · 다른 시드 다른 주행`);
}
{ const s = generateScenario('curve', 1, 0.5); s.world.laneWidth = 3; ok(validateSpec(s).some((e) => e.includes('차선 폭')), '미지원 파라미터(차선 폭)는 오류로 표시'); }
ok(Math.abs(quintic(0)) < 1e-12 && Math.abs(quintic(1) - 1) < 1e-12 && Math.abs(quintic(0.5) - 0.5) < 1e-12 && Math.abs((quintic(1e-4) - quintic(0)) / 1e-4) < 1e-6, '5차 다항식 횡변위: 0→1, 끝점 기울기 0');

// 2) 사건 발생 + 3) 전문가 완주
const N = 12, expertOk = {};
for (const type of TYPE_IDS) {
  let okN = 0; const ev = { red: 0, green: 0, turned: 0, turnWanted: 0, braked: 0, cut: 0, ped: 0 };
  for (let s = 0; s < N; s++) {
    const spec = generateScenario(type, 1000 + s, 0.5), env = new DrivingEnv(); env.resetScenario(spec);
    let r, sawStop = null, minLeadA = 0, cutInLane = false, pedSeen = false;
    do {
      r = env.step(env.expertAct());
      const ego = env.ego, w = env.world;
      if (spec.signal && !sawStop) { const ns = nextSignal(w, ego); if (ns && ns.stopDist < 8 && ns.stopDist > -1) sawStop = ns.state; }
      for (const c of w.cars) if (c.scripted) { if (spec.type === 'lead_hard_brake') minLeadA = Math.min(minLeadA, c.accel ?? 0); if (spec.type === 'cut_in' && c.route.lane === ego.route.lane && c.route.path === ego.route.path) cutInLane = true; }
      if (w.peds.some((p) => p.dart)) pedSeen = true;
    } while (!r.done && !r.truncated);
    if (!r.info.reason) okN++;
    if (sawStop === 'red') ev.red++; if (sawStop === 'green') ev.green++;
    if (spec.nav.turn) { ev.turnWanted++; if (env.stats.turns > 0) ev.turned++; }
    if (minLeadA < -2.5) ev.braked++; if (cutInLane) ev.cut++; if (pedSeen) ev.ped++;
  }
  expertOk[type] = okN;
  const T = SCENARIO_TYPES[type];
  const evOk = T.signal === 'red' ? ev.red >= N * 0.8 : T.signal === 'green' && !T.turn ? ev.green >= N * 0.7 : T.turn ? ev.turned >= N * 0.8 : type === 'lead_hard_brake' ? ev.braked >= N * 0.9 : type === 'cut_in' ? ev.cut >= N * 0.9 : type === 'ped_dart' ? ev.ped >= N * 0.9 : true;
  ok(evOk, `${type} (${T.name}): 사건 ${JSON.stringify(ev)} · 전문가 완주 ${okN}/${N}`);
}
ok(Object.values(expertOk).every((v) => v >= N * 0.75), `전문가가 모든 유형을 대부분 완주 (풀 수 있는 시나리오) ${JSON.stringify(expertOk)}`);

// 4) 난이도 단조성
{
  const dec = [0, 0.5, 1].map((d) => { let s = 0; for (let k = 0; k < 20; k++) s += generateScenario('lead_hard_brake', k, d).actors[0].a0; return s / 20; });
  const gap = [0, 0.5, 1].map((d) => { let s = 0; for (let k = 0; k < 20; k++) s += generateScenario('cut_in', k, d).actors[0].ds; return s / 20; });
  ok(dec[0] > dec[1] && dec[1] > dec[2] && gap[0] > gap[1] && gap[1] > gap[2], `난이도↑ → 급정거 감속 ${dec.map((x) => x.toFixed(1)).join(' > ')} · 끼어들기 간격 ${gap.map((x) => x.toFixed(1)).join(' > ')}`);
}
{ let threw = false; try { buildScenarioWorld({ ...generateScenario('curve', 1), version: 99 }); } catch { threw = true; } ok(threw, '잘못된 명세는 월드를 만들지 않고 오류'); }
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과');
process.exit(fail ? 1 : 0);
