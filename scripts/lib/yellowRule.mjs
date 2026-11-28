// 황색 후보 규칙 R1 (P12 candidateDecision · P13 Phase 0 검증과 같은 정의) — 학습 레이블 생성 선택 경로 전용
//  expertAction(world, car, { lightDecision: lightDecisionR1(world) }) 로 쓴다. 적색·녹색에서는 null(기존 경로).
import { CONFIG } from '../../src/config.js';
const COMF = 3.5, SAFE = 5.0, MAXB = CONFIG.vehicle.maxBrake, MAXA = CONFIG.vehicle.maxAccel, VMAX = CONFIG.vehicle.maxSpeed;
export function physics({ v, d, yRem, hl }) {
  const dc = d + hl, req = (v * v) / (2 * Math.max(0.05, d)), tConst = v > 0.05 ? dc / v : Infinity;
  const tUp = Math.max(0, (VMAX - v) / MAXA), dUp = v * tUp + 0.5 * MAXA * tUp * tUp;
  const tMaxA = dc <= dUp ? (-v + Math.sqrt(v * v + 2 * MAXA * dc)) / MAXA : tUp + (dc - dUp) / VMAX;
  return { req, canStopComfort: req <= COMF, canStopSafe: req <= SAFE, canStopMax: req <= MAXB, canPassConst: tConst <= yRem, canPassMaxA: tMaxA <= yRem };
}
export function candidateDecision(st) { const p = physics(st); if (p.canStopComfort) return 'stop'; if (p.canPassConst) return 'go'; if (p.canStopSafe) return 'stop'; if (p.canPassMaxA) return 'go'; return 'stop'; }
export const yRemOf = (world, sig, car) => { const L = world.lights.L, loc = world.lights._local(sig.inter.id, car.route.path); return L.green + L.yellow - loc; };
export const lightDecisionR1 = (world) => (sig, car) => (sig.state === 'yellow' ? candidateDecision({ v: car.v, d: sig.stopDist, yRem: Math.max(0, yRemOf(world, sig, car)), hl: car.hl }) : null);
