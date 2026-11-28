// 센서 정답/측정 분리 점검 (LISA의 Truth vs Perception 개념을 독립 구현해 검증)
//  1) 정답 누출: 시뮬레이터 내부 정답(계획 차선·기준선 오프셋·회전 계획)만 바꾸면 AI 관측이 바뀌지 않아야 한다
//  2) 정적 검사: 관측 생성기 코드가 정답 함수·필드를 참조하지 않는다
//  3) LiDAR 추적: 빔별 실제 거리·측정 거리·노이즈·맞은 물체·측정 실패가 기록되고 통계가 설정과 맞는다
//  4) 반사율 진단 모드: noCrosswalk는 횡단보도 줄무늬를 없애고, 기본 모드는 그대로
// 사용: node tests/sensor-trace.mjs
import fs from 'node:fs';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_SEG } from '../src/rl/obs.js';
import { reflectanceAt, REFL } from '../src/rl/markings.js';
import { CONFIG } from '../src/config.js';

let fail = 0;
const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };

// 1) 정답 누출 검사
{
  let leaks = 0, checks = 0;
  for (const seed of [900001, 900007, 900013]) {
    const env = new DrivingEnv({ trace: true }); env.reset(seed, 3);
    for (let t = 0; t < 400; t++) {
      const r = env.step(env.expertAct()); if (r.done || r.truncated) break;
      if (t % 40 !== 0) continue;
      const w = env.world, ego = env.ego, dtS = env.dt * env.sub, rad = env.obsB.lastRadar;
      const s0 = env.rng.s, A = env.obsB.frame(w, ego, env.nav, env.prev, dtS, rad);
      const keep = { lane: ego.route.lane, ref: ego.refOffset, plan: ego.plan };
      ego.route.lane = 1 - ego.route.lane; ego.refOffset += 1.7; ego.plan = null;      // 정답(계획) 정보만 변경
      env.rng.s = s0; const B = env.obsB.frame(w, ego, env.nav, env.prev, dtS, rad);
      ego.route.lane = keep.lane; ego.refOffset = keep.ref; ego.plan = keep.plan; env.rng.s = s0;
      checks++; if (A.some((x, i) => x !== B[i])) leaks++;
    }
  }
  ok(leaks === 0 && checks > 20, `정답(계획 차선·기준 오프셋·회전 계획) 변경 시 관측 불변 (${checks}회 검사, 누출 ${leaks})`);
}

// 2) 정적 검사: 관측 생성기 소스에 정답 함수·필드 참조 없음
{
  const src = fs.readFileSync(new URL('../src/rl/obs.js', import.meta.url), 'utf8').replace(/\/\/.*$/gm, '');
  const banned = ['laneErrorNearest', 'laneIndexNearest', 'refOffset', 'route.lane', 'expertAction', 'privileged', 'nextSignal', '.plan'];
  const hits = banned.filter((b) => src.includes(b));
  ok(hits.length === 0, `obs.js가 정답 함수·필드를 참조하지 않음 ${hits.length ? JSON.stringify(hits) : ''}`);
}

// 3) LiDAR 추적 통계
{
  const env = new DrivingEnv({ trace: true }); env.reset(900003, 3);
  const kinds = {}, rel = []; let beams = 0, failed = 0, consistent = 0;
  for (let t = 0; t < 600; t++) {
    const r = env.step(env.expertAct()); if (r.done || r.truncated) break;
    const tr = env.obsB.lastTrace;
    for (const b of tr.beams) {
      beams++; kinds[b.kind] = (kinds[b.kind] || 0) + 1; if (b.failed) failed++;
      if (Math.abs(b.range - (b.trueRange + b.noise)) < 1e-4) consistent++;
      if (!b.failed && b.trueRange > 1 && b.range < CONFIG.sensors.lidar.maxRange) rel.push(b.noise / b.trueRange);
    }
    // 관측 LiDAR 12구역 = 측정 거리의 구역 최솟값/40 인지
    if (t === 100) {
      const R = tr.beams.map((b) => b.range), per = R.length / 12; let same = true;
      for (let k = 0; k < 12; k++) { let m = Infinity; for (let i = Math.floor(k * per); i < Math.floor((k + 1) * per); i++) m = Math.min(m, R[i]); if (Math.abs(m / CONFIG.sensors.lidar.maxRange - tr.frame[k]) > 1e-6) same = false; }
      ok(same, '관측 LiDAR 12구역 = 추적된 측정 거리의 구역 최솟값');
    }
  }
  const m = rel.reduce((a, b) => a + b, 0) / rel.length, sd = Math.sqrt(rel.reduce((a, b) => a + (b - m) ** 2, 0) / rel.length);
  ok(beams > 10000 && consistent === beams, `빔 ${beams}개 모두 측정 = 실제 + 노이즈로 기록`);
  ok(Math.abs(m) < 0.002 && Math.abs(sd - env.sensors.lidarNoise) < 0.0015, `상대 노이즈 평균 ${m.toFixed(4)} · 표준편차 ${sd.toFixed(4)} (설정 ${env.sensors.lidarNoise})`);
  ok((kinds.static || 0) > 0 && (kinds.car || 0) > 0, `맞은 물체 종류 기록 ${JSON.stringify(kinds)} · 측정 실패(빈 공간) ${(failed / beams * 100).toFixed(1)}%`);
  const tr = env.obsB.lastTrace;
  ok(tr.refl.length === 16 && tr.refl.every((c) => Math.abs(c.measured - Math.min(1, Math.max(0, c.truth * env.obsB.road + c.noise))) < 1e-6), '반사율 16칸: 정답 반사율 · 측정값 · 노이즈 기록');
}

// 4) 반사율 진단 모드
{
  const env = new DrivingEnv(); env.reset(900001, 3);
  const net = env.world.network, path = net.paths[0], cw = path.crosswalks[0].s;
  let white = 0, whiteNo = 0, n = 0, oracleLane = 0;
  for (let ds = -1.4; ds <= 1.4; ds += 0.1) for (let d = -6.5; d <= 6.5; d += 0.05) {
    const p = path.pointAt(cw + ds, d); n++;
    if (reflectanceAt(net, p.x, p.z, null) === REFL.white) white++;
    if (reflectanceAt(net, p.x, p.z, null, 'noCrosswalk') === REFL.white) whiteNo++;
    const o = reflectanceAt(net, p.x, p.z, null, 'oracleLanes'); if (o === REFL.yellow) oracleLane++;
  }
  ok(white > n * 0.3 && whiteNo === 0, `횡단보도 구간 흰색: 기본 ${white}/${n} → noCrosswalk ${whiteNo}`);
  ok(oracleLane > 0, `oracleLanes는 횡단보도 구간에도 중앙선 유지 (${oracleLane}점)`);
}
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과');
process.exit(fail ? 1 : 0);
