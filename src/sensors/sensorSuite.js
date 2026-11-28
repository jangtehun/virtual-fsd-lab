// ============================================================================
//  실험용 차량 센서 묶음
//  AI 입력은 오직 여기서 생성된다: 카메라 픽셀, LiDAR 거리, Radar 반사, GPS/IMU, 내비 명령.
//  - NPC의 정확한 위치/도로 중심선/신호 내부 상태를 직접 넣지 않는다.
//  - LiDAR/Radar는 물리적 측정을 흉내 내기 위해 월드 기하에 대해 레이캐스트/반사 계산을 하지만,
//    출력은 "거리/방위/상대속도" 측정값뿐이며 노이즈가 섞인다.
// ============================================================================
import { CONFIG } from '../config.js';
import { prof } from '../util/prof.js';
import { rng, raySegment, rayCircle, rayOBB, wrapAngle, clamp } from '../util/math.js';

const S = CONFIG.sensors;
export const LIDAR_N = S.lidar.rays;
export const RADAR_N = S.radar.maxTargets;
export const RADAR_F = 4;                 // 객체당 특징: 존재, 거리, 방위, 상대속도
export const STATE_N = 19;                // GPS/IMU/차량/내비/지도 전방 특징 수 (한 프레임)
export const RANGING_N = LIDAR_N + RADAR_N * RADAR_F;   // LiDAR + Radar (한 프레임)
// 시간 스태킹: 최근 STACK개 센서 틱을 이어 붙여 입력 (현재 프레임이 각 블록의 맨 앞)
//  벡터 배치 = [Ranging(t), Ranging(t-1), Ranging(t-2) | State(t), State(t-1), State(t-2)]
export const STACK = CONFIG.sensors.stackFrames;
export const RANGING_IN = RANGING_N * STACK;              // 모델 입력 'lidar_radar' 차원
export const STATE_IN = STATE_N * STACK;                  // 모델 입력 'gps_imu_nav' 차원
export const VEC_N = RANGING_IN + STATE_IN;
export const SPEED_IDX = RANGING_IN;                      // 현재 프레임 속도 특징 위치 (학습 가중치 계산용)
export const IMG_W = S.camera.width, IMG_H = S.camera.height, WIDE_SIZE = IMG_W * IMG_H * 3;
// 망원 카메라 (신호등 전용 확대 시야). 관측 이미지 버퍼 = [광각 RGB | 망원 RGB] 이어 붙임
export const TELE_W = S.tele.width, TELE_H = S.tele.height, TELE_SIZE = TELE_W * TELE_H * 3;
export const IMG_SIZE = WIDE_SIZE + TELE_SIZE;

export const STATE_LABELS = [
  '속도', '조향각', '요레이트', '종가속도', '횡가속도', 'GPS x', 'GPS z',
  '경유점1 sin', '경유점1 cos', '경유점2 sin', '경유점2 cos', '목적지 거리',
  '명령:유지', '명령:좌측 차선', '명령:우측 차선', '명령:좌회전', '명령:우회전',
  '지도:정지선 거리', '지도:커브 권장속도',
];

export class SensorSuite {
  // opts.rng: 환경별 노이즈 난수 (병렬 환경 결정론용). 없으면 전역 rng (기존 동작)
  constructor(opts = {}) {
    this.rng = opts.rng || rng;
    this.gpsBias = [0, 0];
    this.prevRadar = new Map(); // 객체 id → 직전 측정 거리 (상대속도 추정용)
    const n = LIDAR_N, fov = (S.lidar.fovDeg * Math.PI) / 180;
    this.lidarAngles = [];
    for (let i = 0; i < n; i++) this.lidarAngles.push(-fov / 2 + (fov * i) / (n - 1));
  }

  reset() { this.gpsBias = [0, 0]; this.prevRadar.clear(); this.hist = []; }
  // LiDAR 거리 비례 노이즈 (인스턴스별 덮어쓰기 가능: 자가진화 1단계 0.005)
  get lidarNoise() { return this._lidarNoise ?? S.lidar.noise; }
  set lidarNoise(v) { this._lidarNoise = v; }

  // ---------------------------------------------------------------- LiDAR ----
  // trace(선택): { beams: [{ trueRange, range, noise, kind, failed }] } — 정답/측정 분리 기록(진단·평가 전용, AI 입력 아님)
  lidar(world, ego, trace = null) {
    const maxR = S.lidar.maxRange;
    const ox = ego.x + Math.cos(ego.h) * 0.3, oz = ego.z + Math.sin(ego.h) * 0.3;
    const segs = world.network.staticSegmentsNear(ox, oz, maxR);
    const cars = world.cars.filter((c) => c !== ego && c.alive && !c.sensorHidden && Math.hypot(c.x - ox, c.z - oz) < maxR + 4);   // sensorHidden: 외부 궤적의 감지 불가 구간
    const peds = world.peds.filter((p) => !p.sensorHidden && Math.hypot(p.x - ox, p.z - oz) < maxR + 1);
    const ranges = new Float32Array(LIDAR_N);
    const dirs = [];
    for (let i = 0; i < LIDAR_N; i++) {
      const a = ego.h + this.lidarAngles[i];
      const dx = Math.cos(a), dz = Math.sin(a);
      dirs.push([dx, dz]);
      let t = maxR, kind = 'none';
      for (const s of segs) { const r = raySegment(ox, oz, dx, dz, s[0], s[1], s[2], s[3]); if (r < t) { t = r; kind = 'static'; } }
      for (const c of cars) { const r = rayOBB(ox, oz, dx, dz, c.x, c.z, c.h, c.hl, c.hw); if (r < t) { t = r; kind = 'car'; } }
      for (const p of peds) { const r = rayCircle(ox, oz, dx, dz, p.x, p.z, CONFIG.pedestrians.radius); if (r < t) { t = r; kind = 'ped'; } }
      const tTrue = t;
      t = clamp(t * (1 + this.rng.gauss() * this.lidarNoise), 0, maxR);
      ranges[i] = t;
      if (trace) trace.beams[i] = { trueRange: tTrue, range: t, noise: t - tTrue, kind, failed: kind === 'none' };
    }
    return { ranges, dirs, ox, oz };
  }

  // ---------------------------------------------------------------- Radar ----
  radar(world, ego, dt) {
    const R = S.radar, half = (R.fovDeg * Math.PI) / 360;
    const c = Math.cos(ego.h), s = Math.sin(ego.h);
    const targets = [];
    const objs = [];
    for (const o of world.cars) if (o !== ego && o.alive && !o.sensorHidden) objs.push({ id: o.id, x: o.x, z: o.z, vx: o.v * Math.cos(o.h), vz: o.v * Math.sin(o.h) });
    for (const p of world.peds) if (!p.sensorHidden) objs.push({ id: p.id, x: p.x, z: p.z, vx: p.vx, vz: p.vz });
    const evx = ego.v * c, evz = ego.v * s;
    for (const o of objs) {
      const dx = o.x - ego.x, dz = o.z - ego.z;
      const dist = Math.hypot(dx, dz);
      if (dist > R.range) continue;
      const bearing = wrapAngle(Math.atan2(dz, dx) - ego.h);
      if (Math.abs(bearing) > half) continue;
      const ux = dx / dist, uz = dz / dist;
      const vr = (o.vx - evx) * ux + (o.vz - evz) * uz; // 도플러: 음수 = 접근
      targets.push({
        id: o.id,
        dist: dist + this.rng.gauss() * R.noise,
        bearing: bearing + this.rng.gauss() * 0.01,
        vr: vr + this.rng.gauss() * 0.1,
      });
    }
    targets.sort((a, b) => a.dist - b.dist);
    const out = targets.slice(0, RADAR_N);
    const feat = new Float32Array(RADAR_N * RADAR_F);
    out.forEach((t, i) => {
      feat[i * 4] = 1;
      feat[i * 4 + 1] = t.dist / R.range;
      feat[i * 4 + 2] = t.bearing / half;
      feat[i * 4 + 3] = clamp(t.vr / 15, -1.5, 1.5);
    });
    return { targets: out, feat };
  }

  // ------------------------------------------------------- GPS / IMU / 내비 ----
  gnssImu(world, ego, nav, dt) {
    const G = S.gps, I = S.imu;
    this.gpsBias[0] = clamp(this.gpsBias[0] + this.rng.gauss() * G.biasWalk * dt, -1.5, 1.5);
    this.gpsBias[1] = clamp(this.gpsBias[1] + this.rng.gauss() * G.biasWalk * dt, -1.5, 1.5);
    const gps = {
      x: ego.x + this.gpsBias[0] + this.rng.gauss() * G.noise,
      z: ego.z + this.gpsBias[1] + this.rng.gauss() * G.noise,
    };
    const imu = {
      yawRate: ego.yawRate + this.rng.gauss() * I.gyroNoise,
      accel: ego.accel + this.rng.gauss() * I.accNoise,
      latAccel: ego.latAccel + this.rng.gauss() * I.accNoise,
      heading: ego.h + this.rng.gauss() * I.headingNoise,
      speed: Math.max(0, ego.v + this.rng.gauss() * 0.05),       // 휠 오도메트리
      steer: ego.steerAngle,                                 // 조향각 센서
    };
    // 내비게이션: 노이즈 낀 GPS 위치를 지도 경로에 맵매칭 → 전방 경유점 방위
    const route = nav.routeInfo(world, gps, imu.heading);
    const st = new Float32Array(STATE_N);
    st[0] = imu.speed / CONFIG.vehicle.maxSpeed;
    st[1] = imu.steer / CONFIG.vehicle.maxSteerAngle;
    st[2] = clamp(imu.yawRate, -1.5, 1.5);
    st[3] = clamp(imu.accel / 5, -2, 2);
    st[4] = clamp(imu.latAccel / 5, -2, 2);
    st[5] = gps.x / 200; st[6] = gps.z / 200;
    st[7] = Math.sin(route.b1); st[8] = Math.cos(route.b1);
    st[9] = Math.sin(route.b2); st[10] = Math.cos(route.b2);
    st[11] = clamp(route.destDist / CONFIG.eval.tripLength, 0, 1.5);
    st[12] = nav.command === 0 ? 1 : 0;
    st[13] = nav.command === -1 ? 1 : 0;
    st[14] = nav.command === 1 ? 1 : 0;
    st[15] = nav.turnCmd === -1 ? 1 : 0;   // 교차로 좌회전 (회전 100m 전 ~ 회전 완료)
    st[16] = nav.turnCmd === 1 ? 1 : 0;    // 교차로 우회전
    // 지도 전방 정보 (지도 + 노이즈 GPS 맵매칭; 신호 상태는 없음 → 신호 색은 카메라로 판단해야 함)
    const hz = nav.mapHorizon ? nav.mapHorizon(world) : { stopDist: Infinity, curveV: Infinity };
    st[17] = clamp(hz.stopDist / 60, 0, 1);                               // 60m 이상/없음 = 1
    st[18] = clamp(hz.curveV / CONFIG.vehicle.maxSpeed, 0, 1.5);
    return { gps, imu, route, state: st };
  }

  // 전체 관측 생성. view: SceneView (카메라 렌더 패스)
  // opts.wideOnly: 광각 카메라만 렌더 / opts.teleCrop [r0, c0, n]: 광각 + 망원 n×n 크롭 창만 렌더 (자가진화)
  read(world, ego, nav, view, dt, imgOut, withCamera = true, opts = {}) {
    let t = performance.now();
    // withCamera=false: 기록/추론에 쓰이지 않는 틱 → 직전 이미지를 미리보기용으로 유지 (GPU 렌더·읽기 생략)
    const image = withCamera || !imgOut ? view.renderSensorCamera(ego, imgOut, opts.teleCrop ? { crop: opts.teleCrop } : !!opts.wideOnly) : imgOut;
    if (withCamera || !imgOut) prof.add('camera', performance.now() - t);
    t = performance.now();
    const lidar = this.lidar(world, ego);
    const radar = this.radar(world, ego, dt);
    prof.add('lidarRadar', performance.now() - t);
    const gi = this.gnssImu(world, ego, nav, dt);
    // 한 프레임 벡터 → 최근 STACK 프레임 스태킹 (리셋 직후에는 현재 프레임으로 채움)
    const r = new Float32Array(RANGING_N);
    for (let i = 0; i < LIDAR_N; i++) r[i] = lidar.ranges[i] / S.lidar.maxRange;
    r.set(radar.feat, LIDAR_N);
    if (!this.hist || !this.hist.length) this.hist = Array.from({ length: STACK }, () => ({ r, s: gi.state }));
    else { this.hist.pop(); this.hist.unshift({ r, s: gi.state }); }
    const vec = new Float32Array(VEC_N);
    for (let k = 0; k < STACK; k++) {
      vec.set(this.hist[k].r, k * RANGING_N);
      vec.set(this.hist[k].s, RANGING_IN + k * STATE_N);
    }
    return { image, vec, lidar, radar, gps: gi.gps, imu: gi.imu, route: gi.route };
  }
}
