// 교차로 신호 제어기. 위상: A초록 → A노랑 → 전적색 → B초록 → B노랑 → 전적색
//  timing: 월드별 신호 시간 덮어쓰기 (자가진화 2단계: 황색 1.5초 딜레마 존). 없으면 CONFIG.lights
import { CONFIG } from '../config.js';

const L0 = CONFIG.lights;
const CYCLE0 = 2 * (L0.green + L0.yellow + L0.allRed);

export class TrafficLights {
  constructor(network, rng, timing = null) {
    this.network = network;
    this.L = { ...L0, ...(timing || {}) };
    this.cycle = 2 * (this.L.green + this.L.yellow + this.L.allRed);
    this.timers = network.intersections.map(() => rng.range(0, this.cycle));
  }
  step(dt) { for (let i = 0; i < this.timers.length; i++) this.timers[i] = (this.timers[i] + dt) % this.cycle; }
  _local(interId, pathId) {
    const L = this.L, t = this.timers[interId], half = L.green + L.yellow + L.allRed;
    return pathId === 0 ? t : (t + half) % this.cycle;
  }

  // 교차로 interId에서 경로 pathId 진입 방향 신호 → 'green' | 'yellow' | 'red'
  state(interId, pathId) {
    if (this.L.alwaysGreen) return 'green';   // 자가진화 2a단계: 신호 항상 녹색
    const local = this._local(interId, pathId), L = this.L;
    if (local < L.green) return 'green';
    if (local < L.green + L.yellow) return 'yellow';
    return 'red';
  }
  // 해당 경로 방향 신호가 '빨강'으로 유지될 남은 시간(보행자 횡단 판단용)
  redRemaining(interId, pathId) {
    if (this.L.alwaysGreen) return 0;
    const local = this._local(interId, pathId), redStart = this.L.green + this.L.yellow;
    if (local < redStart) return 0;
    return this.cycle - local;
  }
  // 경로 pathId 방향 신호의 국소 위상을 local(초)로 맞춤 (0 = 초록 시작). 시나리오 설정용
  setLocal(interId, pathId, local) {
    const half = this.L.green + this.L.yellow + this.L.allRed;
    const t = pathId === 0 ? local : local - half;
    this.timers[interId] = ((t % this.cycle) + this.cycle) % this.cycle;
  }
  getState() { return this.timers.slice(); }
  setState(s) { this.timers = s.slice(); }
}
export const LIGHT_CYCLE = CYCLE0;
