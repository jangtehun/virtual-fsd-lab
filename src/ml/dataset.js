// ============================================================================
//  학습 데이터셋 (청크 기반 타입 배열, 메모리 절약 + IndexedDB 청크 저장)
//  샘플 = (이미지 uint8 [선택], 벡터 float32, 정답 y(실험용 AI: 제어 3 + 보조 인지 7 + 미래 조향 2 = 12, NPC: 3), 가중치, 출처, 검증 여부)
//  이미지 = [광각 RGB | 망원 RGB] (teleSize = 뒤쪽 망원 부분 바이트 수, 0이면 광각만)
//  출처: 0 전문가 시범, 1 DAgger 교정, 2 사고 직전(피드백), 3 사고 재연 시범
// ============================================================================
import { CONFIG } from '../config.js';
import { db } from '../storage/db.js';
import { rng } from '../util/math.js';

export const SOURCE = { EXPERT: 0, DAGGER: 1, INCIDENT: 2, REPLAY: 3 };
export const SOURCE_LABEL = ['전문가 시범', 'DAgger 교정', '사고 피드백', '재연 시범'];

export class Dataset {
  constructor(name, { imgSize = 0, teleSize = 0, vecDim, outDim = 10, cap, chunkSize = CONFIG.data.chunkSize }) {
    this.name = name;            // IndexedDB 스토어 이름
    this.imgSize = imgSize; this.teleSize = teleSize; this.vecDim = vecDim; this.outDim = outDim;
    this.cap = cap; this.chunkSize = chunkSize;
    this.chunks = [];
    this.count = 0;
    this.segCounter = 0;         // 시간적으로 연속된 구간 단위 Train/Val 분리
    this.frameCounter = 0;
    this.dirty = new Set();
    this.version = 0;            // 변경 감지용
  }

  _newChunk() {
    const n = this.chunkSize;
    return {
      img: this.imgSize ? new Uint8Array(n * this.imgSize) : null,
      vec: new Float32Array(n * this.vecDim),
      y: new Float32Array(n * this.outDim),
      w: new Float32Array(n),
      src: new Uint8Array(n),
      val: new Uint8Array(n),
    };
  }
  _loc(i) { return [Math.floor(i / this.chunkSize), i % this.chunkSize]; }

  // 새로운 연속 구간 시작 (리스폰/모드 변경 시 호출 → 검증 데이터 누수 방지)
  newSegment() { this.segCounter++; this.frameCounter = 0; this._segVal = rng.next() < CONFIG.data.valSplit; }

  add(img, vec, y, w = 1, src = SOURCE.EXPERT) {
    if (this._segVal === undefined) this.newSegment();
    if (++this.frameCounter > 60) this.newSegment();
    let i;
    if (this.count < this.cap) {
      i = this.count++;
      const [c] = this._loc(i);
      while (this.chunks.length <= c) this.chunks.push(this._newChunk());
    } else {
      // 가득 차면 무작위 교체 (교정/사고 데이터는 덜 지워지도록)
      i = rng.int(this.count);
      const [c0, k0] = this._loc(i);
      if (this.chunks[c0].src[k0] !== SOURCE.EXPERT && rng.next() < 0.7) i = rng.int(this.count);
    }
    const [c, k] = this._loc(i);
    const ch = this.chunks[c];
    if (img && this.imgSize) ch.img.set(img, k * this.imgSize);
    ch.vec.set(vec, k * this.vecDim);
    ch.y.set(y, k * this.outDim);
    ch.w[k] = w; ch.src[k] = src; ch.val[k] = this._segVal ? 1 : 0;
    this.dirty.add(c);
    this.version++;
    return i;
  }

  splitIndices() {
    const train = [], val = [];
    for (let i = 0; i < this.count; i++) {
      const [c, k] = this._loc(i);
      (this.chunks[c].val[k] ? val : train).push(i);
    }
    // 검증 데이터가 비어 있으면 일부를 강제로 검증용으로
    if (val.length === 0 && train.length > 20) for (let j = 0; j < Math.ceil(train.length * 0.1); j++) val.push(train.pop());
    return { train, val };
  }
  // DART 복귀 샘플 여부: 전문가 시범 중 가중치가 수집 설정 dartWeight와 같은 프레임 (다른 전문가 프레임은 1.0 또는 1.5)
  isDart(i) { const [c, k] = this._loc(i); const ch = this.chunks[c]; return ch.src[k] === SOURCE.EXPERT && ch.w[k] === Math.fround(CONFIG.data.dartWeight); }
  // CONFIG.train.dartTrainWeight === 0이면 DART 복귀 샘플을 뺀 인덱스
  withoutDart(indices) { return CONFIG.train.dartTrainWeight === 0 ? indices.filter((i) => !this.isDart(i)) : indices; }
  indicesBySource(src) {
    const out = [];
    for (let i = 0; i < this.count; i++) { const [c, k] = this._loc(i); if (this.chunks[c].src[k] === src) out.push(i); }
    return out;
  }
  sourceCounts() {
    const cnt = [0, 0, 0, 0];
    for (let i = 0; i < this.count; i++) { const [c, k] = this._loc(i); cnt[this.chunks[c].src[k]]++; }
    return cnt;
  }

  // 배치 채우기. aug: 밝기 지터 범위(숫자) 또는 { brightness, contrast } (광각·망원에 같은 지터: 같은 조명)
  //  out.img = 광각(0~1), out.tele = 망원(0~1, teleSize > 0일 때). 좌우 반전은 하지 않는다.
  fillBatch(indices, out, aug = 0) {
    const { imgSize, teleSize, vecDim, outDim } = this;
    const bright = typeof aug === 'number' ? aug : (aug && aug.brightness) || 0;
    const contrast = typeof aug === 'number' ? 0 : (aug && aug.contrast) || 0;
    const wide = imgSize - teleSize;
    for (let b = 0; b < indices.length; b++) {
      const [c, k] = this._loc(indices[b]);
      const ch = this.chunks[c];
      if (imgSize && out.img) {
        const gain = (1 + (bright ? (rng.next() * 2 - 1) * bright : 0)) / 255;
        const base = k * imgSize;
        if (contrast) {
          // 대비 지터: 이미지 평균 밝기를 기준으로 (p − 평균)·c + 평균, 이후 밝기 배율, 0~1로 자름
          const cf = 1 + (rng.next() * 2 - 1) * contrast;
          const part = (from, n, dst, o) => {
            let m = 0; for (let p = 0; p < n; p++) m += ch.img[from + p]; m /= n;
            for (let p = 0; p < n; p++) { const v = ((ch.img[from + p] - m) * cf + m) * gain; dst[o + p] = v < 0 ? 0 : v > 1 ? 1 : v; }
          };
          part(base, wide, out.img, b * wide);
          if (teleSize && out.tele) part(base + wide, teleSize, out.tele, b * teleSize);
        } else {
          const o = b * wide;
          for (let p = 0; p < wide; p++) out.img[o + p] = ch.img[base + p] * gain;
          if (teleSize && out.tele) { const ot = b * teleSize, bt = base + wide; for (let p = 0; p < teleSize; p++) out.tele[ot + p] = ch.img[bt + p] * gain; }
        }
      }
      out.vec.set(ch.vec.subarray(k * vecDim, (k + 1) * vecDim), b * vecDim);
      out.y.set(ch.y.subarray(k * outDim, (k + 1) * outDim), b * outDim);
      out.w[b] = CONFIG.train.dartTrainWeight != null && this.isDart(indices[b]) ? CONFIG.train.dartTrainWeight : ch.w[k];
    }
  }
  // 저장된 샘플의 정답 일부 수정 (미래 조향 레이블을 나중에 채울 때)
  setY(i, j, v) { const [c, k] = this._loc(i); this.chunks[c].y[k * this.outDim + j] = v; this.dirty.add(c); }
  getImage(i) { const [c, k] = this._loc(i); return this.chunks[c].img.subarray(k * this.imgSize, (k + 1) * this.imgSize); }

  clear() { this.chunks = []; this.count = 0; this.dirty.clear(); this.version++; }

  // 용량 줄이기: 앞쪽(오래된) 전문가 샘플을 제거하는 대신 무작위로 target개만 남김
  trimTo(target) {
    if (this.count <= target) return;
    const keep = [];
    for (let i = 0; i < this.count; i++) keep.push(i);
    for (let i = keep.length - 1; i > 0; i--) { const j = rng.int(i + 1); [keep[i], keep[j]] = [keep[j], keep[i]]; }
    keep.length = target; keep.sort((a, b) => a - b);
    const old = this.chunks, oldCount = this.count;
    this.chunks = []; this.count = 0;
    for (const i of keep) {
      const [c, k] = [Math.floor(i / this.chunkSize), i % this.chunkSize];
      const ch = old[c];
      const j = this.count++;
      const [nc, nk] = this._loc(j);
      while (this.chunks.length <= nc) this.chunks.push(this._newChunk());
      const d = this.chunks[nc];
      if (this.imgSize) d.img.set(ch.img.subarray(k * this.imgSize, (k + 1) * this.imgSize), nk * this.imgSize);
      d.vec.set(ch.vec.subarray(k * this.vecDim, (k + 1) * this.vecDim), nk * this.vecDim);
      d.y.set(ch.y.subarray(k * this.outDim, (k + 1) * this.outDim), nk * this.outDim);
      d.w[nk] = ch.w[k]; d.src[nk] = ch.src[k]; d.val[nk] = ch.val[k];
    }
    void oldCount;
    for (let c = 0; c < this.chunks.length; c++) this.dirty.add(c);
    this._staleChunksFrom = this.chunks.length;
    this.version++;
  }

  bytes() { return this.chunks.length * this.chunkSize * (this.imgSize + this.vecDim * 4 + this.outDim * 4 + 6); }

  // ------------------------------------------------------------ 저장/불러오기 ----
  async save(force = false) {
    const meta = { count: this.count, imgSize: this.imgSize, teleSize: this.teleSize, vecDim: this.vecDim, outDim: this.outDim, chunkSize: this.chunkSize, chunks: this.chunks.length, savedAt: Date.now() };
    const list = force ? this.chunks.map((_, i) => i) : [...this.dirty];
    for (const c of list) {
      const ch = this.chunks[c];
      await db.put(this.name, 'chunk:' + c, {
        img: ch.img ? ch.img.buffer.slice(0) : null, vec: ch.vec.buffer.slice(0), y: ch.y.buffer.slice(0),
        w: ch.w.buffer.slice(0), src: ch.src.buffer.slice(0), val: ch.val.buffer.slice(0),
      });
    }
    // 잘려 나간 청크 삭제
    const keys = await db.keys(this.name);
    for (const k of keys) {
      if (typeof k === 'string' && k.startsWith('chunk:') && Number(k.slice(6)) >= this.chunks.length) await db.del(this.name, k);
    }
    await db.put(this.name, 'meta', meta);
    this.dirty.clear();
    return { chunks: list.length, count: this.count };
  }

  async load() {
    const meta = await db.get(this.name, 'meta');
    if (!meta) return { ok: false, reason: '저장된 데이터 없음' };
    if (meta.imgSize !== this.imgSize || meta.vecDim !== this.vecDim || meta.chunkSize !== this.chunkSize) {
      return { ok: false, reason: `데이터 형식이 현재 CONFIG와 다름 (센서 입력 ${meta.vecDim} → ${this.vecDim}차원: 센서 수/스태킹/해상도 변경됨)` };
    }
    if ((meta.teleSize ?? 0) !== this.teleSize) {
      return { ok: false, reason: `데이터 형식이 현재 CONFIG와 다름 (망원 카메라 ${meta.teleSize ?? 0} → ${this.teleSize}바이트: 망원 카메라 추가/해상도 변경)` };
    }
    if ((meta.outDim ?? 3) !== this.outDim) {
      return { ok: false, reason: `데이터 형식이 현재 CONFIG와 다름 (정답 레이블 ${meta.outDim ?? 3} → ${this.outDim}차원: 보조 인지 레이블 추가됨)` };
    }
    const chunks = [];
    for (let c = 0; c < meta.chunks; c++) {
      const r = await db.get(this.name, 'chunk:' + c);
      if (!r) break;
      chunks.push({
        img: r.img ? new Uint8Array(r.img) : null, vec: new Float32Array(r.vec), y: new Float32Array(r.y),
        w: new Float32Array(r.w), src: new Uint8Array(r.src), val: new Uint8Array(r.val),
      });
    }
    this.chunks = chunks;
    this.count = Math.min(meta.count, chunks.length * this.chunkSize);
    this.dirty.clear();
    this.version++;
    // 저장된 데이터가 현재 한도(예: 모바일 6000프레임)보다 많으면 무작위로 줄여 메모리 초과 방지
    if (this.count > this.cap) { const before = this.count; this.trimTo(this.cap); return { ok: true, count: this.count, trimmed: before }; }
    return { ok: true, count: this.count };
  }

  async wipeStorage() { await db.clear(this.name); }
}
