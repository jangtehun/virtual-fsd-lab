// ============================================================================
//  경로 진행 도우미 (전문가 정책 / NPC 특징 / 월드 공용, 시뮬레이터 내부 상태 사용)
//  차량의 현재 경로(루프 또는 회전 경로)와 예정된 회전(car.plan)을 따라
//  "앞으로 갈 길" 위의 점·곡률을 돌려준다. 실험용 AI 입력에는 사용하지 않는다.
// ============================================================================

// 차량이 지금 달리는 경로 객체
export function routePath(world, car) { return world.network.path(car.route.path); }
export function onConnector(world, car) { return world.network.isConnector(car.route.path); }

// 루프 경로 위에서 예정된 회전이 있으면 { conn, toStart(회전 시작점까지 거리) }
export function pendingTurn(world, car) {
  const p = car.plan;
  if (!p || p.conn < 0 || onConnector(world, car)) return null;
  const conn = world.network.path(p.conn);
  if (conn.entry.path !== car.route.path || conn.entry.dir !== car.route.dir) return null;
  const path = world.network.paths[car.route.path];
  return { conn, toStart: path.ds(car.s, conn.entry.s, car.route.dir) };
}

// 진행 방향 기준 ahead(m) 앞의 경로 점. 회전 예정이면 회전 경로를 따라간다.
export function routePoint(world, car, ahead, offset) {
  const P = routePath(world, car);
  if (P.isConnector) return P.pointAt(car.s + ahead, 0);
  const pt = pendingTurn(world, car);
  if (pt && ahead > pt.toStart && pt.toStart > -2) return pt.conn.pointAt(ahead - pt.toStart, 0);
  return P.pointAt(car.s + car.route.dir * ahead, offset);
}

// 진행 방향 기준 부호 있는 곡률 (+ = 우회전)
export function routeCurvature(world, car, ahead) {
  const P = routePath(world, car);
  if (P.isConnector) return P.curvatureAt(car.s + ahead);
  const pt = pendingTurn(world, car);
  if (pt && ahead > pt.toStart && pt.toStart > -2) return pt.conn.curvatureAt(ahead - pt.toStart);
  return car.route.dir * P.curvatureAt(car.s + car.route.dir * ahead);
}

// 현재 위치에서의 진행 방향 heading
export function travelHeadingAt(world, car) {
  const P = routePath(world, car);
  const p = P.pointAt(car.s);
  return car.route.dir > 0 ? p.heading : p.heading + Math.PI;
}
