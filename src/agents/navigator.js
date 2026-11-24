// 내비게이션(경로 안내): 목적지 설정, 도착 판정, 주행 명령(차선 유지/좌/우 변경) 생성
// 내비는 지도(도로 경로)와 노이즈 낀 GPS만 사용해 "경유점 방위"를 제공한다. (차선 단위 정보 X)
import { CONFIG } from '../config.js';
import { wrapAngle } from '../util/math.js';

export class Navigator {
  constructor() {
    this.command = 0;     // 0 유지, -1 좌측 차선 변경, +1 우측 차선 변경
    this.destS = 0;
    this.hint = -1;
    this.pathId = 0; this.dir = 1;
    this.lastRoute = { b1: 0, b2: 0, destDist: 0 };
  }

  newTrip(world, ego) {
    const path = world.network.paths[ego.route.path];
    this.pathId = ego.route.path; this.dir = ego.route.dir;
    this.destS = path.wrapS(ego.s + ego.route.dir * CONFIG.eval.tripLength);
    this.hint = -1;
  }

  // 도착 여부 반환
  update(world, ego) {
    this.command = ego.lcDir;
    const path = world.network.paths[ego.route.path];
    const rem = path.ds(ego.s, this.destS, ego.route.dir);
    return rem <= 0 && rem > -50;
  }

  routeInfo(world, gps, heading) {
    const path = world.network.paths[this.pathId];
    const pr = path.project(gps.x, gps.z, this.hint, 40);
    this.hint = pr.idx;
    const side = this.dir * world.network.halfRoad * 0.5;
    const w1 = path.pointAt(pr.s + this.dir * 15, side);
    const w2 = path.pointAt(pr.s + this.dir * 35, side);
    const b1 = wrapAngle(Math.atan2(w1.z - gps.z, w1.x - gps.x) - heading);
    const b2 = wrapAngle(Math.atan2(w2.z - gps.z, w2.x - gps.x) - heading);
    const destDist = path.ds(pr.s, this.destS, this.dir);
    this.lastRoute = { b1, b2, destDist, w1, w2 };
    return this.lastRoute;
  }

  destPoint(world) {
    return world.network.paths[this.pathId].pointAt(this.destS, this.dir * world.network.halfRoad * 0.5);
  }

  // AI 주행 중 차선 변경 명령: AI 자신의 Radar 측정으로만 옆 차로 안전 확인
  maybeRequestLaneChange(world, ego, radarTargets, prob) {
    if (ego.lcDir !== 0 || !world.rng.chance(prob) || ego.v < 5) return;
    const nL = CONFIG.road.lanesPerDirection;
    const cand = [];
    if (ego.route.lane > 0) cand.push(-1);
    if (ego.route.lane < nL - 1) cand.push(1);
    if (!cand.length) return;
    const side = world.rng.pick(cand); // +1 = 우측
    for (const t of radarTargets) {
      if (Math.sign(t.bearing) === side && t.dist < 20) return;
    }
    ego.route.lane += side;
    ego.lcDir = side;
  }
}
