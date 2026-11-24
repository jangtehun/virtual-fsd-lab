// ============================================================================
//  NPC 공통 행동 모델 (Behavior Cloning)
//  - NPC는 "중간 수준 인지 결과"(차선 인식 오차, 선행차 간격, 정지 필요 신호, 보행자)를 입력받는다.
//    (12대 NPC 모두에 카메라 CNN을 돌리면 브라우저가 감당할 수 없으므로, 실제 자율주행 스택의
//     인지 모듈 출력에 해당하는 특징을 사용. 실험용 AI는 원시 센서를 사용한다.)
//  - 운전 성향(목표 속도/차간 시간/최소 간격)을 입력으로 넣어 하나의 모델로 다양한 성향을 표현.
//  - 학습된 하나의 모델을 모든 NPC가 공유하며, 일정 주기(inferenceHz)로 배치 추론한다.
// ============================================================================
import { CONFIG } from '../config.js';
import { clamp, wrapAngle, rng } from '../util/math.js';
import { scanObstacles } from './expert.js';
import { routeCurvature, travelHeadingAt, onConnector } from './route.js';
import { NPC_FEAT_N, mlpForward } from '../ml/models.js';

const V = CONFIG.vehicle;

export function npcFeatures(world, car) {
  const conn = onConnector(world, car);
  const dir = conn ? 1 : car.route.dir;
  const ref = conn ? 0 : car.refOffset;
  const f = new Float32Array(NPC_FEAT_N);
  const travel = travelHeadingAt(world, car);
  // 차선(회전 중에는 회전 경로) 인식 결과 (약간의 인지 노이즈). 곡률은 예정된 회전 경로를 따라 측정
  f[0] = clamp((dir * (car.d - ref)) / CONFIG.road.laneWidth + rng.gauss() * 0.01, -2, 2);
  f[1] = clamp(wrapAngle(car.h - travel), -1, 1);
  f[2] = clamp(routeCurvature(world, car, 6) * 20, -2, 2);
  f[3] = clamp(routeCurvature(world, car, 16) * 20, -2, 2);
  f[4] = clamp(routeCurvature(world, car, 30) * 20, -2, 2);
  f[5] = car.v / V.maxSpeed;
  f[6] = car.cruise / V.maxSpeed;
  f[7] = car.headway / 2;
  f[8] = car.minGap / 4;
  f[9] = car.steerAngle / V.maxSteerAngle;
  let lead = null, ped = null, light = null;
  for (const o of scanObstacles(world, car)) {
    if (o.kind === 'car' && (!lead || o.gap < lead.gap)) lead = o;
    if (o.kind === 'ped' && (!ped || o.gap < ped.gap)) ped = o;
    // 정지선과 비보호 좌회전 양보 지점은 같은 '정지 필요 지점' 특징으로 표현 (NPC 모델 형식 유지)
    if ((o.kind === 'light' || o.kind === 'yield' || o.kind === 'box') && (!light || o.gap < light.gap)) light = o;
  }
  f[10] = lead ? clamp(lead.gap / 60, -0.1, 1) : 1;
  f[11] = lead ? clamp((car.v - lead.v) / 10, -1.5, 1.5) : 0;
  f[12] = lead ? 1 : 0;
  f[13] = ped ? clamp(ped.gap / 50, -0.1, 1) : 1;
  f[14] = ped ? 1 : 0;
  f[15] = light ? clamp(light.gap / 60, -0.1, 1) : 1;
  f[16] = light ? 1 : 0;
  // 근거리 정밀 특징 (정지선/선행차 앞 정확한 정지용)
  f[17] = light ? clamp(light.gap / 12, -0.2, 1) : 1;
  f[18] = lead ? clamp(lead.gap / 12, -0.2, 1) : 1;
  f[19] = ped ? clamp(ped.gap / 12, -0.2, 1) : 1;
  return f;
}

export class NPCController {
  constructor() {
    this.active = false;   // true → 학습된 공통 모델로 NPC 운전
    this.mlp = null;
    this.timer = 0;
    this.version = 0;
    this.inferences = 0;
    this.lastBatchMs = 0;
  }
  setModel(mlp, version) { this.mlp = mlp; this.version = version; this.active = !!mlp; }

  computeAll(world, npcs, dt) {
    this.timer -= dt;
    if (this.timer > 0) return;      // 추론 주기 사이에는 직전 제어값 유지
    this.timer += 1 / CONFIG.npc.inferenceHz;
    const t0 = performance.now();
    // 배치 추론: 모든 NPC 특징을 모아 공통 모델 1회 통과
    for (const car of npcs) {
      const out = mlpForward(this.mlp, npcFeatures(world, car));
      car.controls = { steer: out[0], throttle: out[1], brake: out[2] };
      car.driver = 'npc-model';
    }
    this.inferences++;
    this.lastBatchMs = performance.now() - t0;
  }
}
