// P2-3 횡단보도 착시 통제 실험: 모델 고정, 관측의 반사율 입력만 바꿔 같은 블라인드 시드에서 비교
//  A 기존 · B 횡단보도·정지선 페인트 제거(noCrosswalk) · C 거리 전용(반사율 칸을 학습 평균으로 고정 = 정규화 0) · D 진단용 정답 차선 페인트(oracleLanes)
//  지표: 완주, 실패 위치(교차로 접근 녹색/적색, 회전 지시, 일반), 이탈·충돌·신호 위반. Fisher 정확 검정(A 대비)
//  node scripts/sensor-ablation.mjs <출력.json> <모델...>
import fs from 'node:fs';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm, OBS_SEG, FRAME_N, STACK_N } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { nextSignal } from '../src/agents/expert.js';

const [out, ...files] = process.argv.slice(2), N = 50, LEVELS = [3, 5];
const COND = { A: { reflMode: 'normal' }, B: { reflMode: 'noCrosswalk' }, C: { reflMode: 'normal', distOnly: true }, D: { reflMode: 'oracleLanes' } };
function lnC(n, k) { let s = 0; for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i); return s; }
// 2×2 Fisher 정확 검정 (양측): a/n1 vs b/n2
export function fisher(a, n1, b, n2) {
  const K = a + b, N2 = n1 + n2, p = (x) => Math.exp(lnC(n1, x) + lnC(n2, K - x) - lnC(N2, K)), p0 = p(a);
  let s = 0; for (let x = Math.max(0, K - n2); x <= Math.min(K, n1); x++) { const px = p(x); if (px <= p0 * (1 + 1e-9)) s += px; }
  return Math.min(1, s);
}
function context(env, wasConn, sinceTurn) {
  if (wasConn) return 'turn_path';
  if (sinceTurn < 4) return 'after_turn';
  if (env.nav && env.nav.turnCmd !== 0) return 'turn_cmd';
  const ns = nextSignal(env.world, env.ego);
  if (ns && ns.stopDist < 30 && ns.stopDist > -6) return ns.state === 'green' ? 'approach_green' : 'approach_red';
  return 'general';
}
function run(model, cond, level) {
  const pi = policyFromJSON(model), norm = ObsNorm.fromJSON(model.obsNorm), nb = new Float32Array(OBS_N), raw = new Float32Array(OBS_N);
  const env = new DrivingEnv({ reflMode: cond.reflMode }), eps = [];
  for (let s = 0; s < N; s++) {
    let o = env.reset(900000 + s, level), r, wasConn = false, sinceTurn = 99;
    do {
      raw.set(o);
      if (cond.distOnly) for (let k = 0; k < STACK_N; k++) for (let i = OBS_SEG.refl[0]; i < OBS_SEG.refl[1]; i++) raw[k * FRAME_N + i] = norm.mean[k * FRAME_N + i];
      r = env.step(Array.from(pi.forward(norm.apply(raw, nb)))); o = r.obs;
      const conn = env.world.network.isConnector(env.ego.route.path); if (wasConn && !conn) sinceTurn = 0; else sinceTurn += 1 / 15; wasConn = conn;
    } while (!r.done && !r.truncated);
    eps.push({ reason: r.info.reason || null, ctx: r.info.reason ? context(env, wasConn, sinceTurn) : null, dist: env.stats.dist });
  }
  const c = (f) => eps.filter(f).length;
  return { ok: c((e) => !e.reason), depart: c((e) => e.reason === 'departure' || e.reason === 'offroad'), departApproach: c((e) => (e.reason === 'departure' || e.reason === 'offroad') && e.ctx && e.ctx.startsWith('approach')),
    collision: c((e) => e.reason === 'collision'), red: c((e) => e.reason === 'redlight'), meanDist: eps.reduce((a, e) => a + e.dist, 0) / N,
    byCtx: eps.reduce((m, e) => { if (e.reason) { const k = `${e.reason}@${e.ctx}`; m[k] = (m[k] || 0) + 1; } return m; }, {}) };
}
const res = {};
for (const f of files) {
  const m = JSON.parse(fs.readFileSync(f, 'utf8')); res[f] = {};
  for (const lv of LEVELS) {
    res[f][lv] = {};
    for (const [k, cond] of Object.entries(COND)) res[f][lv][k] = run(m, cond, lv);
    const A = res[f][lv].A;
    for (const k of ['B', 'C', 'D']) { const X = res[f][lv][k]; X.pComplete = fisher(X.ok, N, A.ok, N); X.pDepartApproach = fisher(X.departApproach, N, A.departApproach, N); }
    console.log(`${f} L${lv}: ` + Object.entries(res[f][lv]).map(([k, v]) => `${k} 완주 ${v.ok} · 이탈 ${v.depart}(교차로접근 ${v.departApproach}) · 충돌 ${v.collision} · 신호 ${v.red}${v.pComplete !== undefined ? ` · p(완주) ${v.pComplete.toFixed(3)} p(접근이탈) ${v.pDepartApproach.toFixed(3)}` : ''}`).join(' | '));
  }
}
if (out) fs.writeFileSync(out, JSON.stringify({ N, conditions: COND, res }, null, 1));
