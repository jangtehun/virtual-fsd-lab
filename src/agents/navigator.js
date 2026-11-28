// ============================================================================
//  내비게이션(경로 안내)
//  - 경로(trip) = 구간(leg) 목록: [루프 경로] → (교차로 좌/우회전 경로) → [다른 루프 경로 … 목적지]
//  - 내비는 지도(도로 경로)와 노이즈 낀 GPS만으로 현재 구간을 추적하고,
//    "경유점 방위 / 목적지 거리 / 주행 명령(차선 변경, 좌·우회전)"을 실험용 AI에 제공한다. (차선 단위 위치 정보 X)
//  - 차선 준비(회전 차선 이동)와 고장 차량 회피는 실험용 차량 자신의 Radar 측정만으로 판단해 명령을 낸다.
// ============================================================================
import { CONFIG } from '../config.js';
import { wrapAngle } from '../util/math.js';
import { requestLaneChange } from './expert.js';

export class Navigator {
  constructor() {
    this.command = 0;     // 차선 명령: 0 유지, -1 좌측 차선 변경, +1 우측 차선 변경
    this.turnCmd = 0;     // 회전 명령: 0 없음, -1 좌회전, +1 우회전 (회전 100m 전부터 회전 완료까지)
    this.legs = [];
    this.leg = 0;
    this.hint = -1;
    this.toTurn = null;   // 회전 시작점까지 거리 (GPS 기준)
    this.lastRoute = { b1: 0, b2: 0, destDist: 0 };
  }

  // 리스폰/평가 시작 시 내비 기억(피한 정지 물체, 추적 중 물체) 초기화 — 결정론 보장
  reset() { this.avoid = null; this.blockTrack = null; this.legs = []; this.leg = 0; this.hint = -1; this.command = 0; this.turnCmd = 0; this.toTurn = null; this.cur = undefined; }

  getState() { return structuredClone({ command: this.command, turnCmd: this.turnCmd, legs: this.legs, leg: this.leg, hint: this.hint, toTurn: this.toTurn, cur: this.cur, avoid: this.avoid || null, blockTrack: this.blockTrack || null }); }
  setState(st) { Object.assign(this, structuredClone(st)); }

  // 새 목적지: 일정 확률로 다음 교차로에서 좌/우회전해 다른 루프 위의 목적지로 간다
  newTrip(world, ego, opts = {}) {
    const net = world.network, T = CONFIG.eval.tripLength;
    this.leg = 0; this.hint = -1; this.toTurn = null; this.turnCmd = 0; this.blockTrack = null;   // avoid(피한 정지 물체 기억)는 경로가 바뀌어도 유지
    if (net.isConnector(ego.route.path)) {
      // 회전 중에 새 경로가 필요하면 진출 루프를 따라 직진 목적지
      const c = net.path(ego.route.path), Q = net.paths[c.exit.path];
      this.legs = [{ kind: 'conn', conn: c.id }, { kind: 'path', path: c.exit.path, dir: c.exit.dir, endS: Q.wrapS(c.exit.s + c.exit.dir * T), final: true }];
      return;
    }
    const path = net.paths[ego.route.path], dir = ego.route.dir;
    let chosen = null;
    // opts.turn ('left' | 'right'): 시나리오 생성기가 회전 방향을 지정 (난수 소비 없음). 지정이 없으면 기존과 동일
    if (!opts.noTurn && (opts.turn || world.rng.chance(CONFIG.turns.egoTurnProb))) {
      const turn = opts.turn || (world.rng.chance(0.5) ? 'left' : 'right');
      let best = null;
      for (const { inter } of path.intersections) {
        const conn = net.findConnector(inter.id, path.id, dir, turn);
        const toStart = path.ds(ego.s, conn.entry.s, dir);
        if (toStart >= 70 && toStart <= 280 && (!best || toStart < best.toStart)) best = { conn, toStart, inter };
      }
      chosen = best;
    }
    if (chosen) {
      const { conn, toStart } = chosen, Q = net.paths[conn.exit.path];
      const rem = Math.max(60, T - toStart - conn.arcLen);
      this.legs = [
        { kind: 'path', path: path.id, dir, endS: conn.entry.s },
        { kind: 'conn', conn: conn.id },
        { kind: 'path', path: conn.exit.path, dir: conn.exit.dir, endS: Q.wrapS(conn.exit.s + conn.exit.dir * rem), final: true },
      ];
      ego.plan = { conn: conn.id, turn: conn.turn, inter: chosen.inter.id };
    } else {
      this.legs = [{ kind: 'path', path: path.id, dir, endS: path.wrapS(ego.s + dir * T), final: true }];
      ego.plan = null;
    }
  }

  get finalLeg() { return this.legs[this.legs.length - 1]; }

  // 도착 여부 (평가용: 차량의 실제 경로 기록 사용)
  update(world, ego) {
    this.command = ego.lcDir;
    const L = this.finalLeg;
    if (!L || ego.route.path !== L.path || ego.route.dir !== L.dir || ego.plan) return false;
    const rem = world.network.paths[L.path].ds(ego.s, L.endS, L.dir);
    return rem <= 0 && rem > -50;
  }

  _geom(net, L) { return L.kind === 'conn' ? { P: net.path(L.conn), dir: 1 } : { P: net.paths[L.path], dir: L.dir }; }
  _legStart(net, i) { const L = this.legs[i]; return L.kind === 'conn' ? 0 : net.path(this.legs[i - 1].conn).exit.s; }
  _legRemain(net, i, cur) {
    const L = this.legs[i], { P, dir } = this._geom(net, L);
    return L.kind === 'conn' ? P.arcLen - cur : P.ds(cur, L.endS, dir);
  }

  // GPS를 현재 구간에 맵매칭 → 구간 진행/전환 → 경유점 방위·목적지 거리·회전 명령
  routeInfo(world, gps, heading) {
    const net = world.network;
    let pr;
    for (let guard = 0; guard < 3; guard++) {
      const L = this.legs[this.leg], { P } = this._geom(net, L);
      pr = P.project(gps.x, gps.z, this.hint, 40);
      const rem = this._legRemain(net, this.leg, pr.s);
      if (!L.final && rem <= 0 && rem > -30 && this.leg < this.legs.length - 1) { this.leg++; this.hint = -1; continue; }
      break;
    }
    this.hint = pr.idx;
    const cur = pr.s;
    this.cur = cur;
    const w1 = this._ahead(net, cur, 15), w2 = this._ahead(net, cur, 35);
    const b1 = wrapAngle(Math.atan2(w1.z - gps.z, w1.x - gps.x) - heading);
    const b2 = wrapAngle(Math.atan2(w2.z - gps.z, w2.x - gps.x) - heading);
    let destDist = this._legRemain(net, this.leg, cur);
    for (let i = this.leg + 1; i < this.legs.length; i++) destDist += Math.max(0, this._legRemain(net, i, this._legStart(net, i)));
    // 회전 명령
    const L = this.legs[this.leg];
    this.toTurn = null; this.turnCmd = 0;
    if (L.kind === 'conn') this.turnCmd = net.path(L.conn).turn === 'right' ? 1 : -1;
    else if (!L.final) {
      this.toTurn = this._legRemain(net, this.leg, cur);
      const nx = this.legs[this.leg + 1];
      if (nx && nx.kind === 'conn' && this.toTurn < 100) this.turnCmd = net.path(nx.conn).turn === 'right' ? 1 : -1;
    }
    this.lastRoute = { b1, b2, destDist, w1, w2 };
    return this.lastRoute;
  }

  // 지도 전방 정보 (ADAS 지도 horizon): 노이즈 GPS 맵매칭 위치 기준, 지도에 있는 정보만 사용
  //  - stopDist: 경로상 다음 신호 교차로 정지선까지 거리 (m, 없으면 Infinity). 신호 '상태'는 포함하지 않음 → 카메라로 봐야 함
  //  - curveV:   전방 60m 경로 곡률로 계산한 커브 권장 속도 (m/s, 횡가속도 2.3 · 감속 2.2 기준)
  mapHorizon(world) {
    const net = world.network, cur = this.cur;
    if (cur === undefined || !this.legs.length) return { stopDist: Infinity, curveV: Infinity };
    let stopDist = Infinity;
    const L = this.legs[this.leg];
    if (L.kind !== 'conn') {
      const P = net.paths[L.path];
      for (const { s } of P.intersections) {
        const a = P.ds(cur, net.stopLineS(P, s, L.dir), L.dir);
        if (a > -2 && a < stopDist) stopDist = a;
      }
    }
    let curveV = Infinity;
    for (let x = 0; x <= 60; x += 2) {
      const k = Math.abs(this._kappaAhead(net, cur, x)) + 1e-4;
      curveV = Math.min(curveV, Math.sqrt(2.3 / k + 2 * 2.2 * x));
    }
    return { stopDist, curveV };
  }

  // 경로를 따라 dist(m) 앞 지점의 지도 곡률
  _kappaAhead(net, cur, dist) {
    let i = this.leg, s = cur, left = dist;
    for (;;) {
      const L = this.legs[i], { P, dir } = this._geom(net, L);
      const rem = this._legRemain(net, i, s);
      if (!L.final && left > rem && i + 1 < this.legs.length) { left -= Math.max(0, rem); i++; s = this._legStart(net, i); continue; }
      return P.curvatureAt(L.kind === 'conn' ? s + left : s + dir * left);
    }
  }

  // 현재 진행 위치에서 경로를 따라 dist(m) 앞의 지점
  _ahead(net, cur, dist) {
    let i = this.leg, s = cur, left = dist;
    for (;;) {
      const L = this.legs[i], { P, dir } = this._geom(net, L);
      const rem = this._legRemain(net, i, s);
      if (!L.final && left > rem && i + 1 < this.legs.length) { left -= Math.max(0, rem); i++; s = this._legStart(net, i); continue; }
      return L.kind === 'conn' ? P.pointAt(s + left) : P.pointAt(s + dir * left, dir * net.halfRoad * 0.5);
    }
  }

  destPoint(world) {
    const L = this.finalLeg;
    if (!L) return null;
    return world.network.paths[L.path].pointAt(L.endS, L.dir * world.network.halfRoad * 0.5);
  }
  // 시각화용 경로 선 (전방 maxDist까지)
  routePolyline(world, maxDist = 140) {
    const net = world.network;
    if (!this.legs.length) return [];
    const L = this.legs[this.leg], { P } = this._geom(net, L);
    const cur = P.project(world.ego.x, world.ego.z, this.hint, 40).s;
    let total = this._legRemain(net, this.leg, cur);
    for (let i = this.leg + 1; i < this.legs.length; i++) total += Math.max(0, this._legRemain(net, i, this._legStart(net, i)));
    const pts = [];
    for (let d = 0; d <= Math.min(maxDist, total); d += 2) { const p = this._ahead(net, cur, d); pts.push([p.x, p.z]); }
    return pts;
  }

  // ---------------------------------------------------------------------------
  // 실험용 차량의 차선 계획 (센서 틱마다). 실험용 차량 자신의 Radar 측정만으로 옆 차로 안전을 판단.
  //  1) 회전 예정이면 회전 차선(좌회전=안쪽, 우회전=바깥쪽)으로 미리 이동
  //  2) 같은 차로 전방에 정지 물체(고장 차량 등)가 있으면 옆 차로로 회피
  //  3) (AI 주행) 낮은 확률로 무작위 차선 변경 명령 — 명령 수행 능력 학습/평가용
  plan(world, ego, obs, randomProb = 0) {
    if (ego.lcPending || ego.lcDir !== 0 || world.network.isConnector(ego.route.path)) return;
    const L = this.legs[this.leg];
    if (!L || L.kind === 'conn') return;
    const nL = CONFIG.road.lanesPerDirection;
    const speed = obs.imu.speed;
    // Radar 객체를 도로 좌표로 변환: GPS 위치 + IMU 헤딩으로 월드 좌표 복원 → 지도 경로에 투영
    // (커브에서 자차 기준 횡거리가 왜곡되는 문제 방지. GPS 바이어스는 자차·객체에 같이 더해져 상쇄)
    const path = world.network.paths[L.path], dir = L.dir;
    const g = path.project(obs.gps.x, obs.gps.z, this.hint, 40);
    const ch = Math.cos(obs.imu.heading), sh = Math.sin(obs.imu.heading);
    const objs = obs.radar.targets.map((t) => {
      const lon = t.dist * Math.cos(t.bearing), lat = t.dist * Math.sin(t.bearing);
      const x = obs.gps.x + lon * ch - lat * sh, z = obs.gps.z + lon * sh + lat * ch;
      const p = path.project(x, z, g.idx, 80, false);
      return { along: path.ds(g.s, p.s, dir), abs: p.s, rel: (p.d - g.d) * dir, still: Math.abs(t.vr + speed * Math.cos(t.bearing)) < 0.7 };
    });
    const sideClear = (side) => !objs.some((o) => side * o.rel > 1.6 && side * o.rel < 6.5 && o.along > -6 && o.along < 22);
    // 옆 차로 앞쪽(회전 지점 전까지)에 정지 물체가 있으면 그 차로로 미리 가지 않음
    const sideStillAhead = (side, upTo) => objs.some((o) => o.still && side * o.rel > 1.6 && side * o.rel < 6.5 && o.along > 0 && o.along < upTo);
    // 피해 나온 정지 물체를 (지도 위치 기준으로) 12m 이상 지나기 전에는 그 차로로 돌아가지 않음
    // (바로 옆을 지나는 동안에는 전방 Radar 시야 밖이라 보이지 않으므로 위치를 기억해 둔다)
    const av = this.avoid;
    const avoiding = !!av && world.time < av.until && (av.path !== L.path || path.ds(av.abs, g.s, dir) < 12);
    // 1) 정지 물체: 시선 방향 절대 속도 ≈ 0, 같은 차로(도로 좌표 횡거리 1.6m 이내), 4~55m 전방.
    //    지도상 교차로 부근(교차로 30m 이내)의 정지 물체는 신호 대기 줄로 보고 제외
    const interDist = this._interAhead(world, ego);
    const nearInter = interDist < 60;
    const cand = objs.find((o) => o.still && Math.abs(o.rel) < 1.6 && o.along > 4 && o.along < 55 && o.along < interDist - 30);
    // 같은 도로 위치에 1.2초 이상 머문 물체만 '차로를 막은 정지 물체'로 판단
    // (횡단 보행자는 시선 방향 속도가 0이라 정지처럼 보이지만 옆으로 이동하므로 걸러짐)
    const bk = this.blockTrack;
    if (cand && bk && Math.abs(path.ds(bk.abs, cand.abs, 1)) < 2.5 && Math.abs(cand.rel - bk.rel) < 1.0) bk.t += obs.dt || 1 / CONFIG.sensors.sensorHz;
    else this.blockTrack = cand ? { abs: cand.abs, rel: cand.rel, t: 0 } : null;
    if (cand && this.blockTrack && this.blockTrack.t >= 1.2) {
      const side = ego.route.lane > 0 ? -1 : ego.route.lane < nL - 1 ? 1 : 0;
      // 방금 피해 나온 차로로 되돌아가는 왕복을 막음
      if (side && !(avoiding && ego.route.lane + side === this.avoid.lane) && sideClear(side)) {
        this.avoid = { lane: ego.route.lane, until: world.time + 40, abs: cand.abs, path: L.path };
        requestLaneChange(ego, ego.route.lane + side);
      }
      return;
    }
    // 2) 회전 예정: 회전 차선(좌회전=안쪽, 우회전=바깥쪽)으로 미리 이동
    if (ego.plan && this.toTurn !== null && this.toTurn < CONFIG.turns.laneprepDist) {
      const want = world.network.path(ego.plan.conn).entry.lane;
      // 정지 물체를 피해 막 벗어난 차로로는 잠시 돌아가지 않음 (회전 차선이 막혀 있으면 결국 회전 취소 → 재탐색)
      if (ego.route.lane !== want && !(avoiding && want === this.avoid.lane)) {
        const side = Math.sign(want - ego.route.lane);
        if (sideClear(side) && !sideStillAhead(side, Math.min(55, this.toTurn))) requestLaneChange(ego, ego.route.lane + side);
        return;
      }
      if (this.toTurn < 90) return;       // 회전 차선 확보 후 회전 직전에는 차선 유지
    }
    if (randomProb > 0 && !(ego.plan) && !nearInter && speed > 5 && world.rng.chance(randomProb)) {
      const cand = [];
      if (ego.route.lane > 0) cand.push(-1);
      if (ego.route.lane < nL - 1) cand.push(1);
      if (!cand.length) return;
      const side = world.rng.pick(cand);
      if (sideClear(side)) requestLaneChange(ego, ego.route.lane + side);
    }
  }
  // 지도상 다음 교차로까지 거리 (현재 구간 기준)
  _interAhead(world, ego) {
    const L = this.legs[this.leg];
    if (!L || L.kind === 'conn') return 0;
    const path = world.network.paths[L.path];
    let best = Infinity;
    for (const { s } of path.intersections) {
      const a = path.ds(this.cur ?? ego.s, s, L.dir);   // GPS 맵매칭 위치 기준
      if (a > -10 && a < best) best = a;
    }
    return best;
  }
}
