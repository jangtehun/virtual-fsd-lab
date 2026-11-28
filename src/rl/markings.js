// ============================================================================
//  노면 반사율 모델 · 신호등 모델 (V3 PPO 물리 센서 전용)
//  렌더러(sceneView._buildStatic)와 같은 형상 상수로 "그 지점의 노면이 무엇인가"와 "신호 램프가 어디서 어느 쪽을 향하는가"를 계산한다.
//  센서는 이 모델로 반사 밝기·빛의 양만 만들어 내보내며, 차선 오차나 신호 상태 같은 해석값은 내보내지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';

// 반사율 (LiDAR 강도, 0~1)
export const REFL = { asphalt: 0.15, white: 0.9, yellow: 0.85, curb: 0.35, off: 0.25 };
const CURB_W = 1.5;          // 보도·연석 띠 폭 (렌더러와 같음)

// 도로망별 캐시: 경로마다 교차로 박스·횡단보도·정지선 위치
function netInfo(net) {
  if (net._markInfo) return net._markInfo;
  const lanes = net.lanes ?? CONFIG.road.lanesPerDirection;
  const info = { lanes, half: CONFIG.road.laneWidth * lanes, edge: net.edge, W: CONFIG.road.laneWidth };
  net._markInfo = info;
  return info;
}

// 경로 위 (s, d) 지점이 교차로 박스 안인지 (렌더러의 inBox와 같은 판정: 다른 도로 포장면 안)
function inBox(net, path, x, z) {
  return net.intersections.length ? net.insideOtherRoad(path.id, x, z, 0.2) : false;
}

/**
 * 월드 좌표 (x, z)의 노면 반사율. 가장 가까운 루프 경로에 투영해 (s, d)로 판정
 * hint: { [pathId]: idx } 투영 힌트 캐시 (빔마다 재사용해 빠르게)
 */
// mode(진단 실험용, 기본 'normal'): 'noCrosswalk' = 횡단보도·정지선 페인트를 아스팔트로 / 'oracleLanes' = 차선 페인트를 횡단보도·정지선·교차로에서도 끊김 없이(정답 차선 정보 진단)
export function reflectanceAt(net, x, z, hint, mode = 'normal') {
  const I = netInfo(net);
  let best = null;
  for (const path of net.paths) {
    const h = hint ? hint[path.id] : -1;
    const pr = path.project(x, z, h ?? -1, 30);
    if (hint) hint[path.id] = pr.idx;
    const ad = Math.abs(pr.d);
    if (!best || ad < best.ad) best = { path, pr, ad };
  }
  const { path, pr, ad } = best;
  if (ad > I.edge + CURB_W) return REFL.off;
  if (ad > I.edge) return net.intersections.length && net.insideOtherRoad(path.id, x, z, 0.6) ? REFL.asphalt : REFL.curb;
  const d = pr.d, s = pr.s;
  if (mode === 'oracleLanes') return laneLines(I, ad, s);
  if (inBox(net, path, x, z)) return REFL.asphalt;                 // 교차로 박스 안은 페인트 없음
  if (mode === 'noCrosswalk') {
    const nearX = path.crosswalks.some((c) => Math.abs(path.ds(c.s, s)) < 1.8);
    return nearX ? REFL.asphalt : laneLinesOrStop(net, path, I, d, ad, s, false, false);
  }
  // 횡단보도 (지브라: 경로 방향 ±1.5m, 폭 0.55m 줄무늬가 1.1m 간격)
  for (const { s: cs } of path.crosswalks) {
    if (Math.abs(path.ds(cs, s)) < 1.5) {
      for (let dd = -I.half + 0.4; dd <= I.half - 0.4; dd += 1.1) if (Math.abs(d - dd) < 0.275) return REFL.white;
      return REFL.asphalt;
    }
  }
  const nearCw = path.crosswalks.some((c) => Math.abs(path.ds(c.s, s)) < 1.8);
  return laneLinesOrStop(net, path, I, d, ad, s, true, nearCw);
}
// 정지선(0.25m 띠, stop일 때) → 횡단보도 주변 여백(nearCw) → 차선 페인트 (기존 판정 순서 그대로)
function laneLinesOrStop(net, path, I, d, ad, s, stop, nearCw) {
  // 정지선 (차로 쪽 0.3m ~ 도로 반폭, 경로 방향 ±0.25m)
  if (stop) for (const { s: is } of path.intersections) {
    for (const dir of [-1, 1]) {
      const ss = net.stopLineS(path, is, dir);
      if (Math.abs(path.ds(s, ss)) < 0.25 && (dir > 0 ? d >= 0.3 && d <= I.half : d <= -0.3 && d >= -I.half)) return REFL.white;
    }
  }
  if (nearCw) return REFL.asphalt;
  return laneLines(I, ad, s);
}
function laneLines(I, ad, s) {
  if (ad >= 0.12 && ad <= 0.28) return REFL.yellow;                 // 노란 이중 중앙선
  if (ad >= I.half - 0.15 && ad <= I.half) return REFL.white;      // 바깥 흰 실선
  for (let k = 1; k < I.lanes; k++) {                                // 흰 점선 (3m 칠 · 6m 빔)
    if (Math.abs(ad - k * I.W) <= 0.07 && ((s % 9) + 9) % 9 < 3) return REFL.white;
  }
  return REFL.asphalt;
}

// ---------------------------------------------------------------- 신호등 ----
// 렌더러와 같은 배치: 교차로 건너편 우측 코너 기둥의 마스트암 끝(높이 5.2m), 램프는 진입 차량 쪽만 향함
const LAMP_DY = { red: 0.65, yellow: 0, green: -0.65 };
export const LAMP_RGB = { red: [1, 0.16, 0.16], yellow: [1, 0.76, 0.1], green: [0.13, 1, 0.47] };
export function signalHeads(net) {
  if (net._signalHeads) return net._signalHeads;
  const out = [];
  const half = CONFIG.road.laneWidth * (net.lanes ?? CONFIG.road.lanesPerDirection);
  for (const inter of net.intersections) {
    for (let p = 0; p < 2; p++) {
      const path = net.paths[p];
      for (const dir of [-1, 1]) {
        const sFar = inter.s[p] + dir * (net.boxHalf + 0.8);
        const head = path.pointAt(sFar, dir * half * 0.5);
        const travel = dir > 0 ? head.heading : head.heading + Math.PI;
        // 램프 면 법선 = 진행 방향의 반대 (다가오는 차를 향함). 램프는 머리 중심에서 법선 쪽으로 0.32m
        const nx = -Math.cos(travel), nz = -Math.sin(travel);
        out.push({ inter: inter.id, path: p, x: head.x + nx * 0.32, z: head.z + nz * 0.32, y: 5.2, nx, nz });
      }
    }
  }
  net._signalHeads = out;
  return out;
}

/**
 * 전방 위쪽 지향성 조도 센서 (RGB 3채널, 카메라 렌더 없음)
 *  시야: 좌우 ±hfov, 위 0~vfov (센서 높이 1.45m, 차 앞 끝)
 *  각 신호 머리의 켜진 램프 빛 = 밝기 × (램프 정면성)^2 / 거리², 꺼진 램프는 12% (렌더러와 같은 비율)
 */
export function lightSensor(world, ego, rng, opts = {}) {
  const hfov = ((opts.hfovDeg ?? 12) * Math.PI) / 180, vfov = ((opts.vfovDeg ?? 15) * Math.PI) / 180;
  const net = world.network, heads = signalHeads(net);
  const c = Math.cos(ego.h), sn = Math.sin(ego.h);
  const sx = ego.x + c * (ego.hl + 0.1), sz = ego.z + sn * (ego.hl + 0.1), sy = 1.45;
  const out = [0, 0, 0];
  for (const h of heads) {
    const dx = h.x - sx, dz = h.z - sz, dist = Math.hypot(dx, dz);
    if (dist < 1 || dist > 120) continue;
    const fwd = dx * c + dz * sn, lat = -dx * sn + dz * c;
    if (fwd <= 0) continue;
    if (Math.abs(Math.atan2(lat, fwd)) > hfov) continue;
    const state = world.lights.state(h.inter, h.path);
    // 정면성: 램프 법선과 (램프 → 센서) 방향의 코사인 (뒤·옆에서는 0)
    const face = (-dx * h.nx + -dz * h.nz) / dist;
    if (face <= 0) continue;
    for (const k of ['red', 'yellow', 'green']) {
      const el = Math.atan2(h.y + LAMP_DY[k] - sy, dist);
      if (el < 0 || el > vfov) continue;
      const on = k === state ? 1 : 0.12, I = (on * face * face * 400) / (dist * dist), col = LAMP_RGB[k];
      out[0] += I * col[0]; out[1] += I * col[1]; out[2] += I * col[2];
    }
  }
  const amb = opts.ambient ?? 0.05;
  for (let i = 0; i < 3; i++) out[i] = Math.log1p(Math.max(0, out[i] + amb + rng.gauss() * 0.01) * 4);
  return out;
}
