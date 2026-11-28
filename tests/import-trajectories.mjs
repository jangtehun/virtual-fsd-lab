// Scenario Generator Trajectories JSON 가져오기 점검: node tests/import-trajectories.mjs
import fs from 'node:fs';
import { RoadNetwork } from '../src/world/roadNetwork.js';
import { DrivingEnv } from '../src/rl/env.js';
import { importTrajectories, exportTrajectories, parseTrajectoryJSON, toSim, fromSim, sampleAt, LIMITS } from '../src/scenarios/importTrajectories.js';
import { buildScenarioWorld } from '../src/scenarios/generator.js';
import { CONFIG } from '../src/config.js';

let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
const net = new RoadNetwork(), P = net.paths[0], W = CONFIG.road.laneWidth;
const ALIGN = { rotationDeg: 30, tx: 120, tz: -40, scale: 1 };
// 픽스처: 시뮬레이터 도로 위 궤적을 만들어 Scenario Generator 형식(ENU, 정렬 역변환)으로 기록
function track(name, kind, pts, detected = null, dims = null) {
  const T = { time_s: [], x_m: [], y_m: [], speed_mps: [], yaw_rad: [], actor_type: kind, coordinate_reference: 'bounding_box_center', dimensions: dims || { length_m: kind === 'pedestrian' ? 0.5 : 4.6, width_m: kind === 'pedestrian' ? 0.5 : 1.9, height_m: 1.6, actor_type: kind } };
  for (const p of pts) { const e = fromSim(p.x, p.z, p.h, ALIGN); T.time_s.push(p.t); T.x_m.push(+e.x.toFixed(4)); T.y_m.push(+e.y.toFixed(4)); T.speed_mps.push(p.v); T.yaw_rad.push(+e.yaw.toFixed(6)); }
  if (detected) T.detected = pts.map((p) => detected(p.t));
  return [name, T];
}
const s0 = 60, ego0 = P.pointAt(s0, net.laneOffset(1, 0));
const lead = []; for (let t = 0; t <= 20; t += 0.1) { const q = P.pointAt(s0 + 25 + 7 * t, net.laneOffset(1, 0)); lead.push({ t: +t.toFixed(2), x: q.x, z: q.z, h: q.heading, v: 7 }); }
const side = []; for (let t = 0; t <= 20; t += 0.1) { const q = P.pointAt(s0 + 10 + 9 * t, net.laneOffset(1, 1)); side.push({ t: +t.toFixed(2), x: q.x, z: q.z, h: q.heading, v: 9 }); }
const cw = P.crosswalks[0], ped = []; for (let t = 3; t <= 9; t += 0.1) { const d = -(net.edge + 1) + ((t - 3) / 6) * 2 * (net.edge + 1), q = P.pointAt(cw.s, d); ped.push({ t: +t.toFixed(2), x: q.x, z: q.z, h: q.heading + Math.PI / 2, v: (2 * (net.edge + 1)) / 6 }); }
const egoTraj = [{ t: 0, x: ego0.x, z: ego0.z, h: ego0.heading, v: 8 }, { t: 1, x: P.pointAt(s0 + 8, net.laneOffset(1, 0)).x, z: P.pointAt(s0 + 8, net.laneOffset(1, 0)).z, h: ego0.heading, v: 8 }];
const SRC = Object.fromEntries([track('ego', 'vehicle', egoTraj), track('lead', 'vehicle', lead), track('side', 'vehicle', side, (t) => !(t >= 2 && t <= 4)), track('walker', 'pedestrian', ped)]);
fs.mkdirSync('tests/fixtures', { recursive: true });
fs.writeFileSync('tests/fixtures/sg-trajectories.json', JSON.stringify(SRC));

// 기본 좌표 변환 성질
{ const a = toSim(10, 0, 0), b = toSim(0, 10, Math.PI / 2);
  ok(Math.abs(a.x - 10) < 1e-9 && Math.abs(a.z) < 1e-9 && Math.abs(a.h) < 1e-9 && Math.abs(b.z + 10) < 1e-9 && Math.abs(b.h + Math.PI / 2) < 1e-9, 'ENU→시뮬: 동쪽(+x)→+x·heading 0, 북쪽(+y)→−z·heading −π/2 (우측통행 법선 보존)');
  const r = fromSim(...Object.values(toSim(3.2, -7.1, 0.4, ALIGN)), ALIGN); ok(Math.abs(r.x - 3.2) < 1e-9 && Math.abs(r.y + 7.1) < 1e-9 && Math.abs(r.yaw - 0.4) < 1e-9, '정렬 변환 왕복 일치'); }

// 차량 1대 · 여러 대 · 보행자 · 시간/속도 · 정렬
const one = importTrajectories({ lead: SRC.lead }, net, { align: ALIGN, seed: 3 });
ok(!one.errors.length && one.spec.replay.length === 1, '차량 1대 가져오기');
const all = importTrajectories(SRC, net, { align: ALIGN, ego: 'ego', seed: 3 });
ok(!all.errors.length && all.spec.replay.length === 3 && all.spec.replay.filter((a) => a.kind === 'pedestrian').length === 1, `여러 대 + 보행자 가져오기 (경고 ${all.warnings.length})`);
{
  const { world } = buildScenarioWorld(all.spec), leadCar = world.cars.find((c) => c.imported === 'lead'), walker = world.peds.find((p) => p.imported === 'walker');
  let maxErr = 0, vOk = true, pedBefore = null, pedDuring = null;
  for (let k = 0; k < 30 * 12; k++) {
    world.ego.controls = { steer: 0, throttle: 0.2, brake: 0 }; world.step(CONFIG.sim.dt);
    const t = world.time, q = P.pointAt(s0 + 25 + 7 * t, net.laneOffset(1, 0));
    maxErr = Math.max(maxErr, Math.hypot(leadCar.x - q.x, leadCar.z - q.z));
    if (Math.abs(leadCar.v - 7) > 1e-6) vOk = false;
    if (t > 1 && t < 2.9 && pedBefore === null) pedBefore = walker.x > 1e4;
    if (t > 5 && t < 6 && pedDuring === null) pedDuring = Math.abs(P.project(walker.x, walker.z, -1, 30).d) < net.edge + 2;
  }
  ok(maxErr < 0.05, `시간·위치 반영: 재생 위치가 원래 도로 궤적과 일치 (최대 오차 ${(maxErr * 100).toFixed(2)}cm)`);
  ok(vOk, '속도 반영 (speed_mps 7 m/s)');
  ok(pedBefore === true && pedDuring === true, '보행자: 시작 시각 전에는 없고, 횡단 중에는 횡단보도 위');
  const lane = world.ego.route.lane, dErr = Math.abs(world.ego.d) - (lane + 0.5) * W;
  ok(world.ego.route.path === 0 && Math.abs(dErr) < 3, `자차를 외부 궤적('ego')의 첫 자세로 도로에 정렬 배치 (경로 ${world.ego.route.path} · 차선 ${lane})`);
}
// 감지 불가 구간 → 센서에서 숨김
{
  const env = new DrivingEnv({ trace: true }); env.resetScenario(all.spec);
  let hiddenSeen = false, visibleSeen = false;
  for (let k = 0; k < 15 * 6; k++) {
    env.step([0, 0.2]); const car = env.world.cars.find((c) => c.imported === 'side'), t = env.world.time;
    if (t > 2.3 && t < 3.7 && car.sensorHidden) hiddenSeen = true;
    if (t > 4.5 && !car.sensorHidden) visibleSeen = true;
  }
  ok(hiddenSeen && visibleSeen, 'detected=false 구간에는 LiDAR·Radar에서 숨김, 이후 다시 감지');
}
// 지도 매핑 불가 → 오류 (잘못된 위치에 배치하지 않음)
{ const bad = importTrajectories(SRC, net, { align: { rotationDeg: 0, tx: 0, tz: 0 } }); ok(!bad.spec && bad.errors.some((e) => e.includes('지도 매핑 불가')), `정렬 없이 가져오면 오류: ${bad.errors[0] ? bad.errors[0].slice(0, 60) : ''}…`); }
// 형식 오류 · 제한
{ ok(parseTrajectoryJSON({ a: { time_s: [0, 1], x_m: [0], y_m: [0, 1] } }).errors.length === 1, '길이 불일치 오류');
  ok(parseTrajectoryJSON({ a: { time_s: [0, 2, 1], x_m: [0, 0, 0], y_m: [0, 0, 0] } }).errors.length === 1, '시간 역행 오류');
  const many = {}; for (let i = 0; i <= LIMITS.actors; i++) many['a' + i] = { time_s: [0], x_m: [0], y_m: [0] };
  ok(parseTrajectoryJSON(many).errors.some((e) => e.includes('배우 수')), `배우 수 제한 ${LIMITS.actors}`); }
// 저장 후 재불러오기: (1) 시나리오 명세 JSON 왕복 → 같은 주행, (2) Trajectories JSON으로 내보내 다시 가져오기 → 같은 명세
{
  const hash = (spec) => { const env = new DrivingEnv(); env.resetScenario(spec); let h = 0; for (let k = 0; k < 200; k++) { const r = env.step([0.02, 0.3]); for (const c of env.world.cars) h = (h * 31 + Math.round(c.x * 100) + 7 * Math.round(c.z * 100)) | 0; if (r.done) break; } return h; };
  const rt = JSON.parse(JSON.stringify(all.spec));
  ok(hash(all.spec) === hash(rt), '시나리오 명세 저장 → 재불러오기: 같은 주행');
  const exported = exportTrajectories(all.spec), again = importTrajectories(exported, net, { align: ALIGN, seed: 3 });
  const same = again.spec.replay.every((A, i) => { const B = all.spec.replay[i]; return A.name === B.name && A.x.every((v, j) => Math.abs(v - B.x[j]) < 1e-3) && A.z.every((v, j) => Math.abs(v - B.z[j]) < 1e-3); });
  ok(same, 'Trajectories JSON 내보내기 → 다시 가져오기: 궤적 일치 (1mm 이내)');
}
// scenario.generator 원본 코드(Trajectory.as_moving_series + write_trajectory_json)가 만든 파일 가져오기
if (fs.existsSync('tests/fixtures/sg-trajectories-official.json')) {
  const off = JSON.parse(fs.readFileSync('tests/fixtures/sg-trajectories-official.json', 'utf8')), imp = importTrajectories(off, net, { align: ALIGN, ego: 'ego', seed: 4 });
  ok(!imp.errors.length, `scenario.generator가 직접 쓴 Trajectories JSON 가져오기 (배우 ${Object.keys(off).length}, 경고 ${imp.warnings.length})`);
  const L = imp.spec.replay.find((a) => a.name === 'lead');
  // (a) 변환 정확성: 원본 yaw_rad를 변환한 heading = 변환된 점들의 진행 방향 (원본 내부 일관성 보존)
  let maxYaw = 0, maxLat = 0;
  for (let i = 1; i < L.x.length - 1; i++) {
    const dx = L.x[i + 1] - L.x[i], dz = L.z[i + 1] - L.z[i]; if (Math.hypot(dx, dz) < 0.05) continue;
    let dh = L.h[i] - Math.atan2(dz, dx); while (dh > Math.PI) dh -= 2 * Math.PI; while (dh < -Math.PI) dh += 2 * Math.PI; maxYaw = Math.max(maxYaw, Math.abs(dh));
    maxLat = Math.max(maxLat, Math.abs(P.project(L.x[i], L.z[i], -1, 30).d - net.laneOffset(1, 0)));
  }
  ok(maxYaw < 0.035, `원본 yaw_rad → 시뮬 heading = 변환 궤적의 진행 방향 (최대 차이 ${(maxYaw * 57.3).toFixed(2)}°)`);
  // (b) 도로 정렬: 제어점 7m 간격이 반경 30m 코너를 현(chord)으로 자르므로 중심선에서 최대 약 0.2~0.5m 벗어날 수 있음
  ok(maxLat < 0.6, `가져온 차량이 원래 차선 위 (중심 오차 최대 ${(maxLat * 100).toFixed(0)}cm, 코너 현 근사 포함)`);
}
// 시뮬레이션 → 평가까지: AI 정책이 가져온 시나리오를 주행
{
  const { policyFromJSON } = await import('../src/rl/ppo.js'), { ObsNorm, OBS_N } = await import('../src/rl/obs.js');
  const m = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
  const env = new DrivingEnv(); let o = env.resetScenario({ ...all.spec, duration: 20 }), r;
  do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
  ok(true, `L3 후보가 가져온 시나리오 주행: ${r.info.reason ? '실패 ' + r.info.reason : '완주'} · ${env.stats.dist.toFixed(0)}m (평가 파이프라인 연결 확인)`);
}
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
