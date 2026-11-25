// ============================================================================
//  입력 제거 실험 (Ablation)
//  특정 입력 특징을 학습·평가·추론 모두에서 0으로 가려, 모델이 그 특징에 얼마나 의존하는지
//  (지름길 학습 여부)를 측정한다. 기본값은 아무것도 가리지 않음 → 일반 동작에 영향 없음.
// ============================================================================
import { RANGING_IN, STATE_N, STACK, VEC_N } from '../sensors/sensorSuite.js';

// 상태 벡터(한 프레임) 안의 위치 → 스택된 모든 프레임에 적용
export const ABLATION_GROUPS = {
  steerHist: [1],        // 현재 조향각 (IMU/차량 상태) ×3프레임
  gpsAbs: [5, 6],        // 절대 GPS 좌표 ×3프레임
  accelHist: [3],        // IMU 종방향 가속도 ×3프레임 (직전 제동·가속의 결과)
  mapHorizon: [17, 18],  // 지도 전방 정보 (정지선 거리, 커브 권장속도) ×3프레임 — 효과 비교용
};

let maskIdx = null;      // 가릴 vec 인덱스 (null이면 비활성)
let active = [];

export function setInputAblation(groups = []) {
  active = groups.filter((g) => ABLATION_GROUPS[g]);
  const idx = [];
  for (const g of active) for (const j of ABLATION_GROUPS[g]) for (let k = 0; k < STACK; k++) idx.push(RANGING_IN + k * STATE_N + j);
  maskIdx = idx.length ? Int32Array.from(idx) : null;
}
export function getInputAblation() { return active.slice(); }

// rows개 샘플이 이어 붙은 vec 버퍼를 제자리에서 가림
export function maskVecInPlace(buf, rows) {
  if (!maskIdx) return buf;
  for (let b = 0; b < rows; b++) { const o = b * VEC_N; for (let i = 0; i < maskIdx.length; i++) buf[o + maskIdx[i]] = 0; }
  return buf;
}
// 단일 관측 vec → 가린 사본 (원본 관측/기록 데이터는 건드리지 않음)
export function maskedVec(vec) {
  if (!maskIdx) return vec;
  return maskVecInPlace(Float32Array.from(vec), 1);
}
