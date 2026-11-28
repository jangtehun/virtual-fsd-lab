// P10 적신호 전문가 레이블 감사 (학습 없음 · 레이블/전문가 함수 수정 없음 · 추론 전용)
//  저장된 정책(L3 후보 · P9 M4–9 · N4–9)을 블라인드 평가 시드(900000~900049) L3·L5에서 결정론(μ)으로 주행하면서,
//  황색/적색 신호 접근 상태마다 '그 상태에서 전문가가 내놓았을 레이블'(env.expertAct = DAgger 레이블과 같은 함수)을 기록만 한다.
//  행동은 정책 μ만 사용 → 주행 결과는 원래 평가와 같다(에피소드 결과 일치 여부도 저장).
//  상태 5분류 (정지선 거리 d, 속도 v, 필요 감속 req = v²/2d, 0.5초 반응 지연 시 reqLag = v²/2(d − 0.5v)):
//   past      : 이미 정지선 통과(d ≤ −0.5, 전문가는 신호를 무시)
//   yellow    : 황색 판단 구간(d > −0.5)
//   hard      : 적색 · req > 7 m/s²(최대 제동) — 물리적으로 정지 곤란
//   brake_now : 적색 · req ≤ 7 이지만 reqLag > 3.5 — 지금 제동해야 편안/가능 정지
//   safe      : 적색 · reqLag ≤ 3.5 — 여유 있게 정지 가능 (정차 중 포함)
//   (d ≥ 70m: 전문가 탐지 범위 밖 → 'far'로 따로 집계, 5분류 제외)
//  추가: 'expert' = 전문가 행동으로 직접 주행(평가 전용) → 전문가 레이블을 그대로 따랐을 때의 적신호 위반 여부 확인
//  출력: <출력.json>(요약·분포·사건 단위 집계) + <출력>-accel-cases.jsonl.gz(정지 가능 적색의 가속 레이블 전 사례, 결정 단위)
//  node scripts/p10/red-label-audit.mjs [출력.json]
import fs from 'node:fs';
import zlib from 'node:zlib';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { nextSignal, expertAction, scanObstacles } from '../../src/agents/expert.js';

const OUT = process.argv[2] || 'experiments/oss/P10/red-label-audit.json', LEVELS = [3, 5], N = 50, BASE = 900000, MAXB = 7, COMF = 3.5, RANGE = 70;
const MODELS = [['expert', null], ['cand', 'public/models/ppo-l3-candidate.json'], ...[4, 5, 6, 7, 8, 9].map((s) => [`M${s}`, `experiments/oss/P9-verify/M-seed${s}/model.json`]), ...[4, 5, 6, 7, 8, 9].map((s) => [`N${s}`, `experiments/oss/P9-final/N-seed${s}/model.json`])];
const CLS = ['safe', 'brake_now', 'hard', 'yellow', 'past'];
const bucket = (a) => (a <= -0.5 ? 'strongBrake' : a <= -0.05 ? 'brake' : a < 0.05 ? 'hold' : 'accel');
const r3 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? x : Math.round(x * 1000) / 1000);
const res = { def: { levels: LEVELS, n: N, seeds: [BASE, BASE + N - 1], MAXB, COMF, RANGE, reactionLag: 0.5, buckets: 'a≤−0.5 strongBrake · ≤−0.05 brake · <0.05 hold · ≥0.05 accel (정규화 종방향)' }, models: {}, total: {}, accelInStoppableRed: [], yellowGo: { total: 0, arriveAfterRed: 0, stoppableMaxBrake: 0, byModel: {}, cases: [] } };
const T = (o, k) => (o[k] ||= { n: 0, expert: {}, policy: {}, reason: {} });
for (const [name, file] of MODELS) {
  const m = file ? JSON.parse(fs.readFileSync(file, 'utf8')) : null, pi = m ? policyFromJSON(m) : null, norm = m ? ObsNorm.fromJSON(m.obsNorm) : null, nb = new Float32Array(OBS_N);
  const R = (res.models[name] = { file: file || 'expertAct (평가 전용 주행)', classes: {}, far: 0, episodes: {} });
  for (const lv of LEVELS) {
    const env = new DrivingEnv(), out = [];
    for (let s = 0; s < N; s++) {
      let o = env.reset(BASE + s, lv), r;
      do {
        const a = pi ? pi.forward(norm.apply(o, nb)) : env.expertAct(), act = [a[0], a[1]], w = env.world, ego = env.ego;
        const ns = env.nav ? nextSignal(w, ego) : null;
        if (ns && (ns.state === 'red' || ns.state === 'yellow')) {
          const d = ns.stopDist, v = ego.v;
          if (d >= RANGE) R.far++;
          else {
            const req = (v * v) / (2 * Math.max(0.05, d)), dl = d - 0.5 * v, reqLag = dl > 0.05 ? (v * v) / (2 * dl) : (v < 0.3 ? 0 : Infinity);
            const cls = d <= -0.5 ? 'past' : ns.state === 'yellow' ? 'yellow' : req > MAXB ? 'hard' : reqLag > COMF ? 'brake_now' : 'safe';
            const ea = env.expertAct(), ex = expertAction(w, ego), eb = bucket(ea[1]), pb = bucket(act[1]);
            for (const t of [T(R.classes, cls), T(res.total, cls)]) { t.n++; t.expert[eb] = (t.expert[eb] || 0) + 1; t.policy[pb] = (t.policy[pb] || 0) + 1; t.reason[ex.reason] = (t.reason[ex.reason] || 0) + 1; }
            if ((cls === 'safe' || cls === 'brake_now') && eb === 'accel') {
              let lead = null; for (const ob of scanObstacles(w, ego, 70)) if (ob.kind === 'car' || ob.kind === 'ped') { if (!lead || ob.gap < lead.gap) lead = { kind: ob.kind, gap: r3(ob.gap), v: r3(ob.v || 0) }; }
              res.accelInStoppableRed.push({ model: name, inter: ns.inter.id, level: lv, seed: BASE + s, t: r3(env.t), cls, v: r3(v), stopDist: r3(d), req: r3(req), reqLag: r3(reqLag), expertAccel: r3(ea[1]), policyAccel: r3(act[1]), expertReason: ex.reason, targetSpeed: r3(ex.targetSpeed), onConnector: w.network.isConnector(ego.route.path), lead });
            }
            if (cls === 'yellow') {
              const L = w.lights.L, loc = w.lights._local(ns.inter.id, ego.route.path), yRem = L.green + L.yellow - loc, go = !(d > (v * v) / (2 * COMF));
              if (go && v > 0.5) { const yg = res.yellowGo; yg.total++; const late = d / v > yRem; if (late) yg.arriveAfterRed++; if (req <= MAXB) yg.stoppableMaxBrake++;
                (yg.byModel[name] ||= { go: 0, late: 0 }).go++; if (late) yg.byModel[name].late++;
                if (late && yg.cases.length < 400) yg.cases.push({ model: name, level: lv, seed: BASE + s, t: r3(env.t), v: r3(v), stopDist: r3(d), yellowRemaining: r3(yRem), timeToLine: r3(d / v), req: r3(req), expertAccel: r3(ea[1]) }); }
            }
          }
        }
        r = env.step(act); o = r.obs;
      } while (!r.done && !r.truncated);
      out.push(r.info.reason || 'ok');
    }
    R.episodes[lv] = out.reduce((c, x) => ((c[x] = (c[x] || 0) + 1), c), {});
  }
  console.log(`${name}: ${JSON.stringify(R.episodes)} · ${Object.entries(R.classes).map(([k, v]) => `${k} ${v.n}`).join(' · ')}`);
}
// 정지 가능 적색에서의 가속 레이블 사례를 맥락별로 묶음
const A = res.accelInStoppableRed, grp = {};
for (const c of A) { const k = `${c.cls}|${c.expertReason}|${c.v < 2 ? 'v<2' : c.v < 6 ? 'v2-6' : 'v≥6'}|${c.stopDist < 10 ? 'd<10' : c.stopDist < 30 ? 'd10-30' : 'd30-70'}`; grp[k] = (grp[k] || 0) + 1; }
res.accelGroups = Object.fromEntries(Object.entries(grp).sort((a, b) => b[1] - a[1]));
// 사건 단위(같은 모델·도로·교차로에서 0.2초 넘게 끊기지 않은 연속 결정) 집계 + 가속 크기 분포
const ev = []; let cur = null;
for (const c of A) { if (cur && cur.model === c.model && cur.level === c.level && cur.seed === c.seed && cur.inter === c.inter && c.t - cur.tEnd <= 0.2) { cur.tEnd = c.t; cur.n++; cur.maxA = Math.max(cur.maxA, c.expertAccel); cur.minD = Math.min(cur.minD, c.stopDist); cur.maxV = Math.max(cur.maxV, c.v); } else { cur = { model: c.model, level: c.level, seed: c.seed, inter: c.inter, tStart: c.t, tEnd: c.t, n: 1, maxA: c.expertAccel, minD: c.stopDist, maxV: c.v, reason: c.expertReason }; ev.push(cur); } }
const qs = (xs, ps) => { const s = xs.slice().sort((a, b) => a - b); return Object.fromEntries(ps.map((p) => [`p${p}`, s.length ? s[Math.floor((p / 100) * (s.length - 1))] : null])); };
res.accelEvents = { n: ev.length, byModel: ev.reduce((o, e) => ((o[e.model] = (o[e.model] || 0) + 1), o), {}), creepNearLine: ev.filter((e) => e.maxV < 2 && e.minD < 10).length, approachFast: ev.filter((e) => e.maxV >= 6).length, durationSec: qs(ev.map((e) => e.tEnd - e.tStart), [50, 90, 99]), maxAccelLabel: qs(ev.map((e) => e.maxA), [50, 90, 99]), sample: ev.slice(0, 300) };
res.accelMagnitude = qs(A.map((c) => c.expertAccel), [10, 50, 90, 99]);
const stoppable = (res.total.safe?.n || 0) + (res.total.brake_now?.n || 0);
res.summary = { stoppableRedStates: stoppable, accelLabels: A.length, accelRate: stoppable ? A.length / stoppable : null, byClass: Object.fromEntries(CLS.map((k) => [k, res.total[k] || null])) };
fs.mkdirSync('experiments/oss/P10', { recursive: true });
const casesFile = OUT.replace(/\.json$/, '') + '-accel-cases.jsonl.gz';
fs.writeFileSync(casesFile, zlib.gzipSync(A.map((c) => JSON.stringify(c)).join('\n')));
res.accelInStoppableRed = { n: A.length, file: casesFile, note: '결정(1/15초) 단위 전 사례 — 사건 단위 집계는 accelEvents' };
fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log('합계', JSON.stringify(res.summary.byClass)); console.log(`정지 가능 적색 ${stoppable} 상태 중 전문가 가속 레이블 ${A.length} (${(100 * res.summary.accelRate).toFixed(2)}%)`); console.log('맥락', JSON.stringify(res.accelGroups)); console.log('황색 진행', JSON.stringify({ ...res.yellowGo, cases: res.yellowGo.cases.length })); console.log('사건', JSON.stringify({ ...res.accelEvents, sample: undefined }), '가속 크기', JSON.stringify(res.accelMagnitude));
