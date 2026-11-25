// 주행 성능 지표 (실제 측정값만 사용. 평가에는 시뮬레이터의 정답 정보를 써도 됨 - AI 입력과 무관)
import { CONFIG } from '../config.js';

export const FAIL_LABEL = {
  vehicle: '차량 충돌', pedestrian: '보행자 충돌', offroad: '도로 이탈', centerline: '중앙선 침범',
  stall: '주행 정체', redlight: '신호 위반', missedturn: '회전 경로 이탈',
};

export class DriveMetrics {
  constructor() { this.reset(); }
  reset() {
    Object.assign(this, {
      time: 0, distance: 0, runDist: 0, bestRun: 0,
      collisions: 0, pedHits: 0, offroads: 0, centerlines: 0, stalls: 0,
      laneDepartures: 0, redLights: 0, tripsOk: 0, tripsFail: 0,
      turnsOk: 0, missedTurns: 0, hazards: 0, hazardFails: 0,
      gapSum: 0, gapN: 0, laneKeepTime: 0, laneErrSum: 0, laneErrTime: 0, hardBrakes: 0, hardSteers: 0,
      _inDepart: false, _hardB: false, _hardS: false, _prevSteer: 0, _stopT: 0,
    });
  }
  update(ego, dt, net) {
    this.time += dt;
    const ds = ego.v * dt;
    this.distance += ds; this.runDist += ds;
    if (this.runDist > this.bestRun) this.bestRun = this.runDist;
    const e = Math.abs(ego.d - ego.refOffset);
    if (e < 0.6) this.laneKeepTime += dt;
    // 평균 차선 위치 오차: 주행 중(>1m/s), 차선 변경 중이 아닐 때의 |차선 중심 − 차량| 시간 평균 (평가 전용)
    if (ego.v > 1 && ego.lcDir === 0) { this.laneErrSum += Math.min(e, 2) * dt; this.laneErrTime += dt; }
    if (!this._inDepart && e > 1.3 && ego.lcDir === 0) { this._inDepart = true; this.laneDepartures++; this._departEvent = true; }
    else if (this._inDepart && e < 0.8) this._inDepart = false;
    const hb = ego.accel < -CONFIG.eval.hardBrakeDecel;
    if (hb && !this._hardB) this.hardBrakes++;
    this._hardB = hb;
    const sr = Math.abs(ego.steerAngle - this._prevSteer) / dt;
    this._prevSteer = ego.steerAngle;
    const hs = sr > CONFIG.eval.hardSteerRate && ego.v > 3;
    if (hs && !this._hardS) this.hardSteers++;
    this._hardS = hs;
  }
  // 선행차 간격 (정답 기반 평가)
  addGap(gap) { if (gap > 0 && gap < 50) { this.gapSum += gap; this.gapN++; } }
  fail(type) {
    if (type === 'vehicle') this.collisions++;
    else if (type === 'pedestrian') this.pedHits++;
    else if (type === 'offroad') this.offroads++;
    else if (type === 'centerline') this.centerlines++;
    else if (type === 'stall') this.stalls++;
    else if (type === 'missedturn') this.missedTurns++;
    this.tripsFail++;
    this.runDist = 0;
  }
  summary() {
    const trips = this.tripsOk + this.tripsFail;
    return {
      time: this.time, distance: this.distance, bestRun: this.bestRun,
      collisions: this.collisions + this.pedHits, vehicleCollisions: this.collisions, pedHits: this.pedHits,
      offroads: this.offroads, centerlines: this.centerlines, stalls: this.stalls,
      laneDepartures: this.laneDepartures + this.centerlines, redLights: this.redLights,
      tripsOk: this.tripsOk, tripsFail: this.tripsFail,
      turnsOk: this.turnsOk, missedTurns: this.missedTurns, hazards: this.hazards, hazardFails: this.hazardFails,
      successRate: trips ? this.tripsOk / trips : null,
      avgGap: this.gapN ? this.gapSum / this.gapN : null,
      laneKeep: this.time ? this.laneKeepTime / this.time : 0,
      laneErrMean: this.laneErrTime ? this.laneErrSum / this.laneErrTime : null,
      avgSpeed: this.time ? this.distance / this.time : 0,
      hardBrakes: this.hardBrakes, hardSteers: this.hardSteers,
      failures: this.tripsFail,
    };
  }
}
