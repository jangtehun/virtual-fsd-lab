// 교차로 신호 제어기. 위상: A초록 → A노랑 → 전적색 → B초록 → B노랑 → 전적색
import { CONFIG } from '../config.js';

const L = CONFIG.lights;
const CYCLE = 2 * (L.green + L.yellow + L.allRed);

export class TrafficLights {
  constructor(network, rng) {
    this.network = network;
    this.timers = network.intersections.map(() => rng.range(0, CYCLE));
  }
  step(dt) { for (let i = 0; i < this.timers.length; i++) this.timers[i] = (this.timers[i] + dt) % CYCLE; }

  // 교차로 interId에서 경로 pathId 진입 방향 신호 → 'green' | 'yellow' | 'red'
  state(interId, pathId) {
    const t = this.timers[interId];
    const half = L.green + L.yellow + L.allRed;
    const local = pathId === 0 ? t : (t + half) % CYCLE;
    if (local < L.green) return 'green';
    if (local < L.green + L.yellow) return 'yellow';
    return 'red';
  }
  // 해당 경로 방향 신호가 '빨강'으로 유지될 남은 시간(보행자 횡단 판단용)
  redRemaining(interId, pathId) {
    const t = this.timers[interId];
    const half = L.green + L.yellow + L.allRed;
    const local = pathId === 0 ? t : (t + half) % CYCLE;
    const redStart = L.green + L.yellow;
    if (local < redStart) return 0;
    return CYCLE - local;
  }
  getState() { return this.timers.slice(); }
  setState(s) { this.timers = s.slice(); }
}
export const LIGHT_CYCLE = CYCLE;
