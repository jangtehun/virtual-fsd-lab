// 경량 성능 계측기: 구간별 누적 시간(ms)과 호출 수. lab.prof.report()로 조회
export const prof = {
  acc: {}, cnt: {}, t0: performance.now(), simT0: 0, frames: 0,
  add(name, ms) { this.acc[name] = (this.acc[name] || 0) + ms; this.cnt[name] = (this.cnt[name] || 0) + 1; },
  reset(simTime = 0) { this.acc = {}; this.cnt = {}; this.t0 = performance.now(); this.simT0 = simTime; this.frames = 0; },
  report(simTime) {
    const wall = (performance.now() - this.t0) / 1000;
    const out = { wallSec: +wall.toFixed(2), fps: +(this.frames / wall).toFixed(1), simSpeed: +((simTime - this.simT0) / wall).toFixed(2), msPerSec: {}, calls: {} };
    for (const k in this.acc) { out.msPerSec[k] = +(this.acc[k] / wall).toFixed(1); out.calls[k] = this.cnt[k]; }
    return out;
  },
};
