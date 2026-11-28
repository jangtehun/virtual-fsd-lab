// ============================================================================
//  외부 궤적 가져오기: ika RWTH Aachen 'scenario.generator'(Apache-2.0)의 Trajectories JSON → Virtual FSD Lab 시나리오
//  형식 출처(코드 미사용, 형식만 구현): scenario_generator/io/scenario_files.py (write/load_trajectory_json),
//   scenario_elements/road_user/trajectory.py (as_moving_series: time_s, x_m, y_m, speed_mps, yaw_rad),
//   webapp/server.py trajectory_payload (detected, actor_type, coordinate_reference, dimensions),
//   config/default_config.yml import_limits (배우 256 · 배우당 100,000 · 전체 250,000 · |좌표| ≤ 1e7 m · 시간 ≤ 1e6 s)
//
//  좌표 변환 (명시적 계층):
//   1) 원본: OpenDRIVE/ENU 관례 — x 동쪽, y 북쪽, yaw는 +x에서 반시계 [rad], 위치는 바운딩 박스 중심
//   2) 기본 변환: 시뮬레이터 평면 (x, z) = (x_m, −y_m), heading = −yaw  (우측 법선 (−sinθ, cosθ)이 진행 방향 오른쪽이 되도록)
//   3) 정렬 변환(사용자 지정): 배율 scale → 회전 rotationDeg → 평행 이동 (tx, tz)
//   4) 지도 검사: 차량 점이 도로 포장면 밖이면 '지도 매핑 불가' 오류 (잘못된 위치에 배치하지 않음)
// ============================================================================
import { CONFIG } from '../config.js';
import { SCENARIO_VERSION } from './generator.js';

export const LIMITS = { actors: 256, perActor: 100000, total: 250000, absCoord: 1e7, maxTime: 1e6 };
const PED_TYPES = new Set(['pedestrian', 'person', 'vru', 'cyclist', 'bicycle']);

// 1) 형식 검사 + 정규화 (원본 좌표계 그대로)
export function parseTrajectoryJSON(raw) {
  const errors = [], warnings = [], actors = [];
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { actors, errors: ['Trajectory JSON은 배우 이름 → 궤적 객체 매핑이어야 합니다'], warnings };
  const names = Object.keys(raw);
  if (!names.length) errors.push('궤적이 하나도 없습니다');
  if (names.length > LIMITS.actors) errors.push(`배우 수 ${names.length} > 제한 ${LIMITS.actors}`);
  let total = 0;
  for (const name of names) {
    const T = raw[name];
    if (!T || typeof T !== 'object') { errors.push(`${name}: 궤적이 객체가 아닙니다`); continue; }
    const miss = ['time_s', 'x_m', 'y_m'].filter((k) => !Array.isArray(T[k]));
    if (miss.length) { errors.push(`${name}: ${miss.join(', ')} 없음`); continue; }
    const n = T.time_s.length;
    if (T.x_m.length !== n || T.y_m.length !== n) { errors.push(`${name}: time_s·x_m·y_m 길이가 다릅니다`); continue; }
    if (n < 1) { errors.push(`${name}: 점이 없습니다`); continue; }
    if (n > LIMITS.perActor) { errors.push(`${name}: 점 ${n} > 제한 ${LIMITS.perActor}`); continue; }
    total += n;
    const t = T.time_s.map(Number), x = T.x_m.map(Number), y = T.y_m.map(Number);
    if ([...t, ...x, ...y].some((v) => !Number.isFinite(v))) { errors.push(`${name}: 숫자가 아닌 값`); continue; }
    if (x.some((v) => Math.abs(v) > LIMITS.absCoord) || y.some((v) => Math.abs(v) > LIMITS.absCoord)) { errors.push(`${name}: 좌표 범위 초과`); continue; }
    if (t.some((v, i) => v < 0 || v > LIMITS.maxTime || (i && v < t[i - 1]))) { errors.push(`${name}: 시간은 0 이상·비감소여야 합니다`); continue; }
    if (T.coordinate_reference && T.coordinate_reference !== 'bounding_box_center') warnings.push(`${name}: coordinate_reference '${T.coordinate_reference}'는 중심 기준으로 해석`);
    const dim = T.dimensions || {}, type = String(dim.actor_type || T.actor_type || 'vehicle').toLowerCase();
    const kind = PED_TYPES.has(type) ? 'pedestrian' : 'vehicle';
    const sp = Array.isArray(T.speed_mps) && T.speed_mps.length === n ? T.speed_mps.map((v) => (v === null ? null : Number(v))) : null;
    const yaw = Array.isArray(T.yaw_rad) && T.yaw_rad.length === n ? T.yaw_rad.map(Number) : null;
    const det = Array.isArray(T.detected) && T.detected.length === n ? T.detected.map(Boolean) : null;
    if (!sp) warnings.push(`${name}: speed_mps 없음 → 위치 차분으로 계산`);
    if (!yaw) warnings.push(`${name}: yaw_rad 없음 → 진행 방향으로 계산`);
    actors.push({ name, kind, actorType: type, length: Number(dim.length_m ?? (kind === 'pedestrian' ? 0.5 : 4.5)), width: Number(dim.width_m ?? (kind === 'pedestrian' ? 0.5 : 1.8)), t, x, y, speed: sp, yaw, detected: det });
  }
  if (total > LIMITS.total) errors.push(`전체 점 ${total} > 제한 ${LIMITS.total}`);
  return { actors, errors, warnings };
}

// 2)+3) 좌표 변환
export function toSim(x, y, yaw, align = {}) {
  const s = align.scale ?? 1, th = ((align.rotationDeg ?? 0) * Math.PI) / 180, c = Math.cos(th), sn = Math.sin(th);
  const bx = x * s, bz = -y * s;                                   // 기본 변환 ENU → (x, z)
  return { x: bx * c - bz * sn + (align.tx ?? 0), z: bx * sn + bz * c + (align.tz ?? 0), h: yaw === null || yaw === undefined ? null : -yaw + th };
}
export function fromSim(x, z, h, align = {}) {
  const s = align.scale ?? 1, th = ((align.rotationDeg ?? 0) * Math.PI) / 180, c = Math.cos(-th), sn = Math.sin(-th);
  const ux = x - (align.tx ?? 0), uz = z - (align.tz ?? 0), bx = ux * c - uz * sn, bz = ux * sn + uz * c;
  return { x: bx / s, y: -bz / s, yaw: h === null || h === undefined ? null : -(h - th) };
}

// 4) 지도 검사: 차량은 포장면(가장자리 + 0.5m) 안, 보행자는 보도 포함(가장자리 + 보도 + 1m) 안
export function mapCheck(net, simActors) {
  const report = [];
  for (const A of simActors) {
    const lim = A.kind === 'pedestrian' ? net.edge + CONFIG.road.sidewalkWidth + 1 : net.edge + 0.5;
    let off = 0;
    for (let i = 0; i < A.x.length; i++) {
      let best = Infinity;
      for (const P of net.paths) best = Math.min(best, Math.abs(P.project(A.x[i], A.z[i], -1, 30).d));
      if (best > lim) off++;
    }
    report.push({ name: A.name, kind: A.kind, offRoad: off, n: A.x.length, frac: off / A.x.length });
  }
  return report;
}

// 원본 → 시나리오 명세 (시뮬레이터 좌표로 변환된 궤적 포함). opts: { align, map: { citySeed }, ego: '배우 이름'|null, duration, tolerance, seed }
export function importTrajectories(raw, net, opts = {}) {
  const P = parseTrajectoryJSON(raw);
  if (P.errors.length) return { spec: null, errors: P.errors, warnings: P.warnings };
  const align = opts.align || {}, simActors = P.actors.map((A) => {
    const pts = A.x.map((_, i) => toSim(A.x[i], A.y[i], A.yaw ? A.yaw[i] : null, align));
    const x = pts.map((p) => p.x), z = pts.map((p) => p.z);
    // yaw·속도 보완 (없으면 차분)
    const h = pts.map((p, i) => { if (p.h !== null) return p.h; const j = Math.min(i + 1, pts.length - 1), k = j === i ? i - 1 : i; return k < 0 ? 0 : Math.atan2(z[j] - z[k], x[j] - x[k]); });
    const v = A.x.map((_, i) => { if (A.speed && A.speed[i] !== null) return A.speed[i] * (align.scale ?? 1); const j = Math.min(i + 1, A.x.length - 1), k = j === i ? i - 1 : i; if (k < 0) return 0; const dt = A.t[j] - A.t[k]; return dt > 0 ? Math.hypot(x[j] - x[k], z[j] - z[k]) / dt : 0; });
    return { name: A.name, kind: A.kind, length: A.length, width: A.width, t: A.t, x, z, h, v, detected: A.detected };
  });
  const check = mapCheck(net, simActors), tol = opts.tolerance ?? 0.02, bad = check.filter((c) => c.kind === 'vehicle' && c.frac > tol);
  if (bad.length) return { spec: null, errors: bad.map((b) => `지도 매핑 불가: ${b.name}의 점 ${(b.frac * 100).toFixed(0)}%(${b.offRoad}/${b.n})가 도로 밖 — 정렬 변환(align)을 확인하거나 이 지도에서는 지원하지 않습니다`), warnings: P.warnings, mapCheck: check };
  const warnings = [...P.warnings, ...check.filter((c) => c.kind === 'pedestrian' && c.frac > 0).map((c) => `${c.name}: 보행자 점 ${c.offRoad}개가 도로·보도 밖`)];
  let egoPose = null;
  const actors = simActors.filter((A) => {
    if (opts.ego && A.name === opts.ego) { egoPose = { x: A.x[0], z: A.z[0], h: A.h[0], v: A.v[0] }; return false; }
    return true;
  });
  if (opts.ego && !egoPose) return { spec: null, errors: [`ego로 지정한 배우 '${opts.ego}'가 없습니다`], warnings };
  const tEnd = Math.max(...simActors.map((A) => A.t[A.t.length - 1]));
  const spec = {
    version: SCENARIO_VERSION, id: opts.id || `imported-${opts.seed ?? 1}`, type: 'imported', seed: opts.seed ?? 1, difficulty: null, duration: opts.duration ?? Math.max(10, Math.min(300, Math.ceil(tEnd))),
    world: { kind: 'city', lanes: 2, minR: null, citySeed: opts.map?.citySeed ?? null, npcCount: 0, pedCount: 0 },
    ego: egoPose ? { placement: 'pose', pose: egoPose, lane: 0, speed: egoPose.v, lat: 0, headingDeg: 0 } : { placement: 'random', lane: 0, speed: 8, lat: 0, headingDeg: 0 },
    signal: null, nav: { turn: null }, actors: [], pedestrians: [],
    replay: actors.map((A) => ({ name: A.name, kind: A.kind, length: A.length, width: A.width, t: A.t, x: A.x.map((v) => +v.toFixed(4)), z: A.z.map((v) => +v.toFixed(4)), h: A.h.map((v) => +v.toFixed(5)), v: A.v.map((v) => +v.toFixed(4)), detected: A.detected })),
    source: { format: 'scenario.generator Trajectories JSON', align, actors: P.actors.length },
    sensor: { lidarNoise: 0.005, reflNoise: 0.03, roadGain: 1 },
  };
  return { spec, errors: [], warnings, mapCheck: check };
}

// 시나리오 명세의 재생 궤적 → Trajectories JSON (같은 형식으로 내보내기: 저장·재불러오기 왕복용)
export function exportTrajectories(spec, align = spec.source?.align || {}) {
  const out = {};
  for (const A of spec.replay) {
    const pts = A.x.map((_, i) => fromSim(A.x[i], A.z[i], A.h[i], align));
    out[A.name] = { time_s: A.t.slice(), x_m: pts.map((p) => +p.x.toFixed(4)), y_m: pts.map((p) => +p.y.toFixed(4)), speed_mps: A.v.map((v) => +(v / (align.scale ?? 1)).toFixed(4)), yaw_rad: pts.map((p) => +p.yaw.toFixed(5)), actor_type: A.kind === 'pedestrian' ? 'pedestrian' : 'vehicle', coordinate_reference: 'bounding_box_center', ...(A.detected ? { detected: A.detected.slice() } : {}), dimensions: { length_m: A.length, width_m: A.width, actor_type: A.kind === 'pedestrian' ? 'pedestrian' : 'vehicle' } };
  }
  return out;
}

// 시각 t의 보간 상태 (구간 선형; 범위 밖이면 null)
export function sampleAt(A, t) {
  const T = A.t, n = T.length;
  if (t < T[0] || t > T[n - 1]) return null;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
  const u = T[hi] > T[lo] ? (t - T[lo]) / (T[hi] - T[lo]) : 0, L = (a) => a[lo] + (a[hi] - a[lo]) * u;
  let dh = A.h[hi] - A.h[lo]; while (dh > Math.PI) dh -= 2 * Math.PI; while (dh < -Math.PI) dh += 2 * Math.PI;
  return { x: L(A.x), z: L(A.z), h: A.h[lo] + dh * u, v: L(A.v), detected: A.detected ? A.detected[u < 0.5 ? lo : hi] : true };
}
