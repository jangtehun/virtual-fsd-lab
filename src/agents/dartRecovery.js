// ============================================================================
//  DART 차선 복귀 집중 수집 (전문가 데이터 수집 전용, 특권 정보 사용 = 정답 생성 쪽만)
//
//  전문가 시범만으로 학습하면 AI는 "차선 중앙에서 벗어난 장면"을 본 적이 없어, 조금 틀어지면 복귀하지 못하고
//  오차가 누적된다(사건의 약 70%가 차선 이탈). 그래서 수집 중에:
//    1) 안전한 일반 차로 주행 상태에서 짧은 조향 외란(±0.20~0.32, 0.6~1.0초)으로 차선 중심에서 0.35~0.65m 밀어낸다.
//       - 이 '밀어내기' 구간은 기록하지 않는다 (외란이 섞인 조작을 정답으로 배우지 않도록)
//    2) 외란이 끝나면 전문가가 중앙으로 되돌리는 '복귀' 구간(1.5~2.0초, 횡오차 ≤ 0.10m까지)만
//       전문가 정답 조향으로 가중치 2.5를 주어 기록한다.
//    3) 전체 기록 중 복귀 샘플 비율을 20~25%로 유지한다 (직진 주행 안정성 보호).
//  상태는 world.dart에 있어 World.snapshot()/restore()에 함께 저장·복원된다.
// ============================================================================
import { CONFIG } from '../config.js';
import { rng } from '../util/math.js';
import { onConnector, pendingTurn } from './route.js';
import { nextSignal } from './expert.js';

const D = () => CONFIG.data;
const uni = ([a, b]) => a + (b - a) * rng.next();

// 정지 대기 중 중복 프레임(같은 장면 반복)을 남길 확률. 기본 25%, DART 복귀 비율이 목표 하한(20%) 미만이면 15%로
// 낮춰 무의미한 반복 프레임 대신 복귀 샘플 비율을 맞춘다 (수집 주기 조절). 가속·출발 프레임은 영향 없음.
export function idleKeepProb(stats) {
  const C = D();
  if (!C.dartRecovery || !stats || !stats.total) return 0.25;
  return stats.dart / stats.total < C.dartRatio[0] ? 0.15 : 0.25;
}

export function newDartState() { return { phase: 'idle', t: 0, steer: 0, dur: 0, target: 0, cool: 0, sign: 0 }; }

// 횡방향 오차 (현재 기준 차선 중심 대비, m)
export function laneError(car) { return car.d - car.refOffset; }

// 지금 외란을 걸어도 안전한가 + 밀어낼 방향(+1/−1, 0이면 불가)
function safeSign(world, car, a) {
  const net = world.network, R = CONFIG.road;
  if (!car.alive || car.v < D().dartMinSpeed) return 0;
  if (onConnector(world, car)) return 0;                                   // 교차로 회전 중
  const pt = pendingTurn(world, car);
  if (pt && pt.toStart < 30) return 0;                                     // 회전 접근
  if (car.lcDir !== 0 || car.lcPending) return 0;                          // 차선 변경 중
  // 회피(돌발 위험)·양보·보행자 대응·급제동 중이면 금지. 허용: 순항, 커브, 먼 선행차 추종,
  // 먼 적색 신호를 향한 완만한 감속(정지선 25m 이상: 아래 신호 조건) — 장애물 회피가 아니고 횡방향 여유도 충분
  if (!['cruise', 'curve', 'follow', 'red light'].includes(a.reason)) return 0;
  if ((a.obstacles || []).some((o) => o.gap < (o.kind === 'car' ? 18 : 30))) return 0;   // 전방 차량/보행자 근접
  const sig = nextSignal(world, car);
  if (sig && sig.stopDist > -2 && sig.stopDist < 25) return 0;             // 신호 교차로 근접
  if (Math.abs(laneError(car)) > 0.25) return 0;                           // 이미 중앙에서 벗어나 있음
  // 도로 경계 여유: 최대 이탈(0.65m) + 관성 여유 0.35m 밀려도 중앙선을 넘지 않고 연석에서 0.3m 이상 떨어져야 함
  const push = D().dartDev[1] + 0.35, dir = car.route.dir;
  const ok = (sg) => {
    const dd = dir * (car.d + sg * dir * push);                            // 진행 방향 기준 오른쪽 + 좌표
    if (dd - car.hw < 0.3) return false;                                   // 중앙선 침범
    if (dd + car.hw > net.edge - 0.3) return false;                        // 연석 근접
    // 밀려 들어갈 쪽 옆 차로에 차량이 있으면 금지
    const P = net.path(car.route.path);
    for (const o of world.cars) {
      if (o === car || !o.alive || o.route.path !== car.route.path) continue;
      const ds = P.ds(car.s, o.s, dir);
      if (Math.abs(ds) > 25) continue;
      if (Math.abs(o.d - (car.d + sg * dir * push)) < R.laneWidth * 0.75) return false;
    }
    return true;
  };
  const sg = rng.next() < 0.5 ? 1 : -1;
  return ok(sg) ? sg : ok(-sg) ? -sg : 0;
}

/**
 * 수집 중 매 시뮬 스텝 호출.
 * a: 전문가 행동, stats: { total, dart } (기록 프레임 수, 복귀 프레임 수)
 * 반환: { steerAdd: 외란 조향(밀어내기 중), record: 이 순간을 기록해도 되는가, weight: 기록 시 가중치(null이면 기본), dart: 복귀 샘플 여부 }
 */
export function dartStep(world, car, a, dt, stats) {
  if (!world.dart) world.dart = newDartState();
  const s = world.dart, C = D();
  s.t += dt;
  if (s.phase === 'push') {
    const e = Math.abs(laneError(car));
    // 관성 보정: 외란을 끊어도 조향 복원·헤딩 때문에 더 밀려나므로, 약 0.25초 뒤 예상 이탈로 판정
    const ev = s.prevE === undefined ? 0 : (e - s.prevE) / dt;
    s.prevE = e;
    // 목표 이탈 도달·지속 시간 종료·위험 발생(장애물 근접 등) → 외란 종료, 복귀 시작
    if (e + Math.max(0, ev) * 0.25 >= s.target || s.t >= s.dur || !car.alive || (a.obstacles || []).some((o) => o.gap < 15)) { s.phase = 'recover'; s.t = 0; s.prevE = undefined; }
    else return { steerAdd: s.steer, record: false, weight: null, dart: false };
  }
  if (s.phase === 'recover') {
    const e = Math.abs(laneError(car));
    if (!car.alive || s.t >= C.dartRecover[1] || (s.t >= C.dartRecover[0] && e <= C.dartRecoverTol)) { s.phase = 'idle'; s.t = 0; s.cool = C.dartCooldown; }
    else return { steerAdd: 0, record: true, weight: C.dartWeight, dart: true };
  }
  // idle: 복귀 샘플 비율이 목표 범위 중앙(22.5%)보다 낮을 때만 새 외란 시작
  s.cool -= dt;
  const ratio = stats.total ? stats.dart / stats.total : 0;
  const mid = (C.dartRatio[0] + C.dartRatio[1]) / 2;
  if (s.cool <= 0 && ratio < mid && stats.total >= 0) {
    const sg = safeSign(world, car, a);
    if (sg) {
      Object.assign(s, { phase: 'push', t: 0, sign: sg, steer: sg * uni(C.dartSteer), dur: uni(C.dartPush), target: uni(C.dartDev) });
      return { steerAdd: s.steer, record: false, weight: null, dart: false };
    }
  }
  return { steerAdd: 0, record: true, weight: null, dart: false };
}
