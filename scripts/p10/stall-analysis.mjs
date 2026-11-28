// P10 정체(stall) 시계열 분석 (학습 없음 · 추론 전용 · 행동은 정책 μ만, 전문가 출력은 기록만)
//  환경의 정체 판정(env.js): 속도 < 1 m/s가 3초 넘게 이어지고, 그동안 전문가는 출발하려 함(throttle > 0.15)이며 정지선 12m 안 비녹색 신호가 아님
//  기록: 실패 직전 20초(300결정) 링 버퍼 · 비종료 '머뭇거림'(v<1 & 전문가 출발 의도, ≥1초) 사건 · 적신호 정차 후 녹색 전환 → 재출발 지연
//  node scripts/p10/stall-analysis.mjs [출력.json]
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal, expertAction, scanObstacles } from '../../src/agents/expert.js';
import { laneErrorNearest } from '../../src/ai/scenarios.js';

const OUT = process.argv[2] || 'experiments/oss/P10/stall-analysis.json', LEVELS = [2, 3, 5], N = 50, BASE = 900000, WIN = 300;
const MODELS = [['cand', 'public/models/ppo-l3-candidate.json'], ...[4, 5, 6, 7, 8, 9].map((s) => [`M${s}`, `experiments/oss/P9-verify/M-seed${s}/model.json`]), ...[4, 5, 6, 7, 8, 9].map((s) => [`N${s}`, `experiments/oss/P9-final/N-seed${s}/model.json`])];
const r2 = (x) => (x === null || x === undefined ? null : Math.round(x * 100) / 100);
const grp = (n) => (n === 'cand' ? 'cand' : n[0]);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const res = { def: { levels: LEVELS, n: N, window: '20s', stallRule: 'v<1 for >3s while expert throttle>0.15, not near non-green light' }, models: {}, stalls: [], groups: {} };

function classify(w) {
  const e = w[w.length - 1], L = w.slice(-45), stopped = w.filter((x) => x.v < 1);
  const nearSig = e.sig && e.sig.d < 40 && e.sig.d > -1, redBefore = w.some((x) => x.sig && x.sig.state !== 'green' && x.sig.d < 15 && x.sig.d > -1 && x.v < 1);
  const lead = L.filter((x) => x.lead && x.lead.gap < 20), steerAct = mean(L.map((x) => Math.abs(x.act[0]))), latMove = Math.abs((L[L.length - 1].le ?? 0) - (L[0].le ?? 0));
  let ctx;
  if (nearSig && redBefore && e.sig.state === 'green') ctx = 'no_restart_after_red';
  else if (nearSig) ctx = `signal_${e.sig.state}`;
  else if (lead.length) ctx = 'obstacle';
  else if (L.some((x) => x.conn) || e.turn) ctx = 'turn';
  else ctx = 'open_road';
  const kind = ctx === 'obstacle' ? (steerAct > 0.12 || latMove > 0.4 ? 'avoidance_attempt' : 'hesitation') : 'hesitation';
  // 시계열 패턴: 감속 형태 · 정지-출발 진동 · 정체 중 정책 종방향 명령
  let cross = 0; for (let i = 1; i < w.length; i++) if ((w[i - 1].v >= 1) !== (w[i].v >= 1)) cross++;
  const firstSlow = w.findIndex((x) => x.v < 1), pre = firstSlow > 15 ? w.slice(firstSlow - 15, firstSlow) : [];
  const decel = pre.length ? (pre[0].v - pre[pre.length - 1].v) / (pre.length / 15) : null;
  const stallPart = w.slice(-45);
  const maxLe = Math.max(...w.map((x) => Math.abs(x.le ?? 0)));
  return { ctx, kind, oscillations: cross, decelBeforeStop: r2(decel), suddenStop: decel !== null && decel > 4,
    policyAccelDuringStall: r2(mean(stallPart.map((x) => x.act[1]))), expertAccelDuringStall: r2(mean(stallPart.map((x) => x.ex))), policyNonPositive: mean(stallPart.map((x) => (x.act[1] <= 0.02 ? 1 : 0))),
    maxLaneErr20s: r2(maxLe), offLaneBeforeStall: maxLe > 1.0, laneErrAtStall: r2(e.le), stoppedSec: r2(stopped.length / 15), vMax20s: r2(Math.max(...w.map((x) => x.v))) };
}

for (const [name, file] of MODELS) {
  const m = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  const R = (res.models[name] = { reasons: {}, hesitations: 0, hesitationSec: 0, hesitationThenDepart10s: 0, restarts: [], noRestart: 0, steps: 0 });
  for (const lv of LEVELS) {
    const env = new DrivingEnv(), rs = (R.reasons[lv] = {});
    for (let s = 0; s < N; s++) {
      let o = env.reset(BASE + s, lv), r; const ring = []; let hes = 0, pendingHes = [], redStop = null;
      do {
        const a = pi.forward(norm.apply(o, nb)), act = [a[0], a[1]], w = env.world, ego = env.ego, ns = env.nav ? nextSignal(w, ego) : null, ex = expertAction(w, ego);
        let lead = null; for (const ob of scanObstacles(w, ego, 40)) if (ob.kind === 'car' || ob.kind === 'ped') { if (!lead || ob.gap < lead.gap) lead = { gap: r2(ob.gap), v: r2(ob.v || 0) }; }
        const conn = w.network.isConnector(ego.route.path);
        const rec = { t: r2(env.t), v: r2(ego.v), act: [r2(act[0]), r2(act[1])], ex: r2(ex.throttle - ex.brake), exReason: ex.reason, sig: ns ? { state: ns.state, d: r2(ns.stopDist) } : null, lead, conn, turn: env.nav ? env.nav.turnCmd : 0, le: conn ? null : r2(laneErrorNearest(w, ego)) };
        ring.push(rec); if (ring.length > WIN) ring.shift();
        // 비종료 머뭇거림: 전문가는 출발(throttle>0.15)하려는데 v<1
        const sigBlock = ns && ns.state !== 'green' && ns.stopDist > -1 && ns.stopDist < 12;
        if (ego.v < 1 && ex.throttle > 0.15 && !sigBlock) hes++; else { if (hes >= 15) { R.hesitations++; R.hesitationSec += hes / 15; pendingHes.push(env.t); } hes = 0; }
        // 적신호 정차 → 녹색 전환 후 재출발 지연
        if (ns && ns.state === 'red' && ns.stopDist < 12 && ns.stopDist > -1 && ego.v < 0.5) redStop = { inter: ns.inter.id, green: null };
        if (redStop && ns && ns.inter.id === redStop.inter && ns.state === 'green' && redStop.green === null) redStop.green = env.t;
        if (redStop && redStop.green !== null && ego.v > 1) { R.restarts.push(r2(env.t - redStop.green)); redStop = null; }
        r = env.step(act); o = r.obs; R.steps++;
        if (r.info.reason === 'departure' || r.info.reason === 'offroad') R.hesitationThenDepart10s += pendingHes.filter((t0) => env.t - t0 < 10).length;
      } while (!r.done && !r.truncated);
      const why = r.info.reason || 'ok'; rs[why] = (rs[why] || 0) + 1;
      if (redStop && redStop.green !== null) R.noRestart++;
      if (why === 'stall') res.stalls.push({ model: name, group: grp(name), level: lv, seed: BASE + s, t: r2(env.t), ...classify(ring), lastExpertReason: ring[ring.length - 1].exReason, series: ring.filter((_, i) => i % 3 === 0).map((x) => [x.t, x.v, x.act[1], x.ex, x.sig ? x.sig.state[0] + x.sig.d : null, x.lead ? x.lead.gap : null, x.le]) });
    }
  }
  console.log(`${name}: ${JSON.stringify(R.reasons)} · 머뭇거림 ${R.hesitations}회(${R.hesitationSec.toFixed(0)}s) · 재출발 지연 평균 ${mean(R.restarts)?.toFixed(2)}s (n=${R.restarts.length}) · 녹색 후 미출발 종료 ${R.noRestart}`);
}
for (const g of ['cand', 'M', 'N']) {
  const S = res.stalls.filter((x) => x.group === g), c = (k) => S.reduce((o, x) => ((o[x[k]] = (o[x[k]] || 0) + 1), o), {});
  const Ms = Object.entries(res.models).filter(([n]) => grp(n) === g).map(([, v]) => v), restarts = Ms.flatMap((v) => v.restarts);
  res.groups[g] = { models: Ms.length, stalls: S.length, byCtx: c('ctx'), byKind: c('kind'), byLevel: c('level'), suddenStop: S.filter((x) => x.suddenStop).length, offLaneBefore: S.filter((x) => x.offLaneBeforeStall).length, oscillationMean: r2(mean(S.map((x) => x.oscillations))),
    policyAccelDuringStall: r2(mean(S.map((x) => x.policyAccelDuringStall))), expertAccelDuringStall: r2(mean(S.map((x) => x.expertAccelDuringStall))), policyNonPositiveFrac: r2(mean(S.map((x) => x.policyNonPositive))),
    hesitationsPerModel: r2(mean(Ms.map((v) => v.hesitations))), hesitationSecPerModel: r2(mean(Ms.map((v) => v.hesitationSec))), hesitationThenDepart10s: Ms.reduce((a, v) => a + v.hesitationThenDepart10s, 0),
    restartLatency: { n: restarts.length, mean: r2(mean(restarts)), p90: r2(restarts.slice().sort((a, b) => a - b)[Math.floor(0.9 * (restarts.length - 1))] ?? null), over3s: restarts.filter((x) => x > 3).length }, noRestartEnd: Ms.reduce((a, v) => a + v.noRestart, 0) };
  console.log(g, JSON.stringify(res.groups[g]));
}
fs.mkdirSync('experiments/oss/P10', { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(res));
