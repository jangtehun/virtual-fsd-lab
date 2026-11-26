// ============================================================================
//  하이브리드 횡방향 제어기 (인지·제어 분리, CONFIG.control.lateral = 'hybrid')
//
//  AI 신경망의 '보조 인지 헤드' 추론값만 입력으로 쓴다 (특권 정답값 사용 없음):
//    predLane : aux_reg[0] = 차선 중심 대비 횡오차 (진행 방향 오른쪽 +) / (차선폭/2) / 1.5
//    predCurv : aux_reg[1] = 전방 5~20m 평균 경로 곡률 × 20
//  그리고 차량 자체 센서인 휠 속도(IMU speed)만 추가로 쓴다.
//
//  조향각 δ = atan(L·κ̂)                         (곡률 피드포워드)
//            − (ωn²·L / v²)·ê − (2ζωn·L / v²)·ė̂  (PD 피드백, 속도 스케줄링)
//  횡오차 동역학 ë ≈ v²·δ/L 를 고유진동수 ωn, 감쇠비 ζ의 2차계로 만드는 게인이다.
//  ê는 15Hz 추론값이라 1차 저역통과 필터로 다듬고, ė̂는 필터된 ê의 차분을 다시 거른 값이다.
//
//  교차로 회전: 내비게이션(노이즈 GPS 맵매칭)이 회전 구간(connector) 안이거나 회전 시작점 근처라고 판단하면
//  AI의 직접 조향 출력(end2end)으로 부드럽게 넘긴다. 회전 경로에서는 차선 오차 기준선이 바뀌기 때문.
// ============================================================================
import { CONFIG } from '../config.js';
import { clamp } from '../util/math.js';

export function newLateralState() { return { e: null, ef: 0, de: 0, t: null }; }

// 회전 블렌딩 가중치 (0 = 하이브리드, 1 = end2end). 내비 상태(GPS 맵매칭 결과)만 사용
export function turnBlend(nav) {
  if (!nav || !nav.legs || !nav.legs.length) return 0;
  const C = CONFIG.control, L = nav.legs[nav.leg];
  if (L && L.kind === 'conn') return 1;
  if (nav.toTurn === null || nav.toTurn === undefined || nav.turnCmd === 0) return 0;
  return clamp((C.turnBlendStart - nav.toTurn) / Math.max(0.1, C.turnBlendStart - C.turnBlendFull), 0, 1);
}

/**
 * st: newLateralState(), predLane/predCurv: 신경망 보조 헤드 출력(정규화 값), v: 휠 속도(m/s),
 * t: 현재 시각(s, 추론 시각), 반환: 정규화 조향 [-1, 1]
 */
export function hybridSteer(st, predLane, predCurv, v, t) {
  const C = CONFIG.control, V = CONFIG.vehicle;
  const e = predLane * 1.5 * CONFIG.road.laneWidth * 0.5;   // m
  const kappa = predCurv / 20;                               // 1/m
  if (st.e === null) { st.ef = e; st.de = 0; }
  else {
    const dt = Math.max(1e-3, t - st.t);
    const a = clamp(dt / (C.laneFilterTau + dt), 0, 1);
    const ef = st.ef + a * (e - st.ef);
    const raw = (ef - st.ef) / dt;
    const b = clamp(dt / (C.rateFilterTau + dt), 0, 1);
    st.de += b * (raw - st.de);
    st.ef = ef;
  }
  st.e = e; st.t = t;
  const vv = Math.max(C.minSpeed, v);
  const wn = C.omegaN, z = C.zeta, Lw = V.wheelBase;
  const kp = (wn * wn * Lw) / (vv * vv), kd = (2 * z * wn * Lw) / (vv * vv);
  const delta = Math.atan(Lw * kappa) * C.ffGain - kp * st.ef - kd * st.de;
  return clamp(delta / V.maxSteerAngle, -1, 1);
}
