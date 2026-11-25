// ============================================================================
//  미래 조향 레이블 채우기
//  샘플을 기록할 때 미래 조향 칸 [0.4초 뒤, 0.8초 뒤]은 일단 현재 조향으로 채워 두고,
//  시뮬레이션 시간이 0.4초·0.8초 흐른 뒤의 실제 전문가 조향(같은 주행 궤적)으로 덮어쓴다.
//  - 연속 구간이 끊기면(리스폰·모드 전환) reset() → 남은 샘플은 현재 조향 값(기본) 유지
//  - 시간이 거꾸로 가면(스냅샷 복원) 해당 대기 샘플은 폐기
//  - 데이터셋이 가득 차 같은 자리에 새 샘플을 덮어쓰면, 이전 대기 항목은 제거
// ============================================================================
export const FUT_TIMES = [0.4, 0.8];

export class FutureLabeler {
  constructor(dataset, idx) { this.ds = dataset; this.idx = idx; this.pending = []; }
  reset() { this.pending = []; }
  queue(i, t) {
    this.pending = this.pending.filter((p) => p.i !== i);
    this.pending.push({ i, t, done: 0 });
  }
  fill(now, steer) {
    if (!this.pending.length) return;
    const keep = [];
    for (const p of this.pending) {
      const age = now - p.t;
      if (age < -1e-6) continue;
      while (p.done < FUT_TIMES.length && age >= FUT_TIMES[p.done] - 1e-6) { this.ds.setY(p.i, this.idx + p.done, steer); p.done++; }
      if (p.done < FUT_TIMES.length) keep.push(p);
    }
    this.pending = keep;
  }
}
