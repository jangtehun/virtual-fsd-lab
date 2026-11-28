// 실패율 기반 적응형 커리큘럼
//  - 유형별 난이도 d∈[0,1]: 최근 창(window)의 성공률이 목표 대역 [lo, hi]보다 높으면 d↑, 낮으면 d↓ (무조건 올리지 않음)
//  - 유형 선택 가중치 = (1 − 성공률) + floor → 약한 유형을 더 자주
//  - 보존(retain): 확률 retainFrac로 기존 L1·L2 레벨 에피소드를 섞어 기존 능력 유지
//  - 학습 시드는 1~800000 범위에서만 (평가 900000~·검증 500000~과 분리)
import { TYPE_IDS, generateScenario } from './generator.js';
import { RNG } from '../util/math.js';

export class AdaptiveCurriculum {
  constructor(opts = {}) {
    this.types = opts.types || TYPE_IDS;
    this.lo = opts.lo ?? 0.6; this.hi = opts.hi ?? 0.8; this.step = opts.step ?? 0.1; this.window = opts.window ?? 16;
    this.retainLevels = opts.retainLevels ?? [1, 2]; this.retainFrac = opts.retainFrac ?? 0.25; this.floor = opts.floor ?? 0.15;
    this.rng = new RNG(opts.seed ?? 1); this.make = opts.make || generateScenario;   // make(type, seed, d) → 명세 (테스트에서 교체 가능)
    this.state = Object.fromEntries(this.types.map((t) => [t, { d: opts.d0 ?? 0.2, recent: [], total: 0, ok: 0, history: [] }]));
  }
  rate(t) { const r = this.state[t].recent; return r.length ? r.reduce((a, b) => a + b, 0) / r.length : 0.5; }
  // 다음 학습 과제: { kind: 'scenario', type, spec } | { kind: 'level', level, seed }
  next() {
    const seed = 1 + this.rng.int(800000);
    if (this.retainLevels.length && this.rng.next() < this.retainFrac) return { kind: 'level', level: this.retainLevels[this.rng.int(this.retainLevels.length)], seed };
    const w = this.types.map((t) => 1 - this.rate(t) + this.floor), tot = w.reduce((a, b) => a + b, 0);
    let u = this.rng.next() * tot, i = 0; while (u > w[i] && i < w.length - 1) u -= w[i++];
    const type = this.types[i];
    return { kind: 'scenario', type, spec: this.make(type, seed, this.state[type].d) };
  }
  report(task, success) {
    if (task.kind !== 'scenario') return;
    const S = this.state[task.type]; S.recent.push(success ? 1 : 0); S.total++; if (success) S.ok++;
    if (S.recent.length >= this.window) {
      const r = this.rate(task.type), d0 = S.d;
      if (r > this.hi) S.d = Math.min(1, S.d + this.step); else if (r < this.lo) S.d = Math.max(0, S.d - this.step);
      S.history.push({ n: S.total, rate: +r.toFixed(2), d: +d0.toFixed(2), next: +S.d.toFixed(2) });
      S.recent = [];
    }
  }
  summary() { return Object.fromEntries(this.types.map((t) => [t, { d: +this.state[t].d.toFixed(2), done: this.state[t].total, success: this.state[t].total ? +(this.state[t].ok / this.state[t].total).toFixed(2) : null }])); }
}
