// ============================================================================
//  시선 집중 히트맵 (Grad-CAM)
//  마지막 합성곱 층(cam_conv3, 8×8×48) 활성화 A와, 선택한 출력 y(조향/제동/신호 인식)의
//  A에 대한 기울기 ∂y/∂A로 "AI가 그 판단을 내릴 때 카메라의 어디를 근거로 삼았는지"를 계산한다.
//    가중치 w_k = 평균_{i,j} ∂y/∂A_ijk,   CAM_ij = ReLU( Σ_k w_k · A_ijk )
//  - 학습된 레이어를 그대로 재사용: 카메라 합성곱 부분으로 A를 만들고, 그 뒤 Dense 레이어들을
//    A에 다시 적용해 y를 만든 뒤 A에 대해 미분 (역전파는 Dense 부분만 → 가볍다).
//  - 표시용 분석 도구이며 주행 제어·학습에는 쓰이지 않는다.
// ============================================================================
import * as tf from '@tensorflow/tfjs';

export const SAL_TARGET_LABEL = { auto: '자동', steer: '조향', brake: '제동', light: '신호 인식' };
const LIGHT_KO = ['신호 없음', '적색 신호', '황색 신호', '녹색 신호'];

export class GradCAM {
  constructor() { this.model = null; this.ok = false; }

  _prep(model) {
    if (this.model === model) return this.ok;
    this.model = model; this.ok = false;
    try {
      const L = (n) => model.getLayer(n);
      for (const n of ['cam_conv3', 'cam_feat', 'rng_d1', 'rng_d2', 'st_d1', 'fusion', 'fuse_d1', 'fuse_d2', 'steer', 'pedals', 'aux_light']) L(n);
      this.trunk = tf.model({ inputs: model.inputs[0], outputs: L('cam_conv3').output });
      this.flat = model.layers.find((l) => l.getClassName() === 'Flatten');
      this.L = L;
      try { L('long_accel'); this.accel = true; } catch { this.accel = false; }   // 가속도 출력 모델 (페달은 고정 변환)
      try { L('tele_feat'); this.tele = true; } catch { this.tele = false; }      // 망원 카메라 브랜치 (히트맵은 광각 기준)
      this.ok = !!this.flat;
    } catch { this.ok = false; }
    return this.ok;
  }

  // cam_conv3 활성화 a3 → 융합 특징 h (모델 그래프와 같은 연산, 드롭아웃은 추론 모드라 생략)
  _head(a3, r, s, t) {
    const L = this.L;
    const x = L('cam_feat').apply(this.flat.apply(a3));
    const h = L('fusion').apply(t ? [x, r, s, t] : [x, r, s]);
    return L('fuse_d2').apply(L('fuse_d1').apply(h));
  }

  /**
   * inputs: [카메라 (1,64,64,3), lidar_radar (1,N), 상태 (1,M), 망원 (1,32,32,3)] 텐서 (호출자가 정리)
   * target: 'auto' | 'steer' | 'brake' | 'light'
   * hint: 직전 모델 출력(10차원, 선택). '자동' 대상 결정에 쓰여 GPU 읽기를 한 번으로 줄인다.
   * 반환: { map: Float32Array(h*w) 0~1, h, w, target, label, pos(양의 기울기 대체 여부), out: [조향, 가속, 제동] } 또는 null
   */
  compute(model, inputs, target = 'auto', hint = null) {
    if (!this._prep(model)) return null;
    const L = this.L;
    // '자동' 대상: 지금 AI가 하고 있는 가장 두드러진 판단 (힌트가 없으면 직전 결과 기준)
    const prev = hint && hint.length >= 10 ? hint : this.lastOut;
    let t = target;
    if (t === 'auto') {
      if (!prev) t = 'steer';
      else {
        let lk = 0; for (let i = 1; i < 4; i++) if (prev[6 + i] > prev[6 + lk]) lk = i;
        t = prev[2] > 0.3 ? 'brake' : Math.abs(prev[0]) > 0.15 ? 'steer' : lk > 0 ? 'light' : 'steer';
      }
    }
    const res = tf.tidy(() => {
      const a3 = this.trunk.apply(inputs[0]);
      const r = L('rng_d2').apply(L('rng_d1').apply(inputs[1]));
      const s = L('st_d1').apply(inputs[2]);
      // 망원 특징 (광각 히트맵 계산에서는 상수 취급)
      const tl = this.tele ? L('tele_feat').apply(L('tele_flat').apply(L('tele_conv2').apply(L('tele_conv1').apply(inputs[3])))) : null;
      const h0 = this._head(a3, r, s, tl);
      const pedFrom = (h) => this.accel ? L('pedals').apply([L('long_accel').apply(h), inputs[2]]) : L('pedals').apply(h);
      const steerT = L('steer').apply(h0), pedT = pedFrom(h0), lightT = L('aux_light').apply(h0);
      const outs = tf.concat([steerT, pedT, lightT], 1);                       // [1, 7]
      const sgn = steerT.sign().add(0.5).sign();                                // 0 → +1
      const lk = lightT.argMax(1);
      const f = (a) => {
        const h = this._head(a, r, s, tl);
        if (t === 'steer') return L('steer').apply(h).mul(sgn).sum();         // 현재 조향 방향으로 더 꺾게 만드는 근거
        // 제동 근거: 페달 모델은 제동 출력, 가속도 모델은 감속 의도(−가속도; 페달 변환의 0 구간에도 기울기 유지)
        if (t === 'brake') return this.accel ? L('long_accel').apply(h).neg().sum() : L('pedals').apply(h).slice([0, 1], [1, 1]).sum();
        return L('aux_light').apply(h).mul(tf.oneHot(lk, 4)).sum();            // 예측한 신호 클래스의 근거
      };
      const g = tf.grad(f)(a3);                                                 // [1,8,8,48]
      const camStd = tf.relu(a3.mul(g.mean([1, 2], true)).sum(-1)).reshape([-1]);       // 표준 Grad-CAM
      const camPos = a3.mul(tf.relu(g).mean([1, 2], true)).sum(-1).reshape([-1]);     // 양의 기울기만 (대체용)
      return tf.concat([camStd, camPos, outs.reshape([-1])]);                   // GPU → CPU 읽기 1회
    });
    const v = res.dataSync(); res.dispose();
    const n = (v.length - 7) / 2, hw = Math.round(Math.sqrt(n));
    let mx = 0; for (let i = 0; i < n; i++) mx = Math.max(mx, v[i]);
    let off = 0, pos = false;
    if (mx <= 1e-8) { pos = true; off = n; mx = 0; for (let i = n; i < 2 * n; i++) mx = Math.max(mx, v[i]); }
    const map = new Float32Array(n);
    if (mx > 1e-8) for (let i = 0; i < n; i++) map[i] = Math.max(0, v[off + i]) / mx;
    const o = v.subarray(2 * n);
    const steer = o[0], light = [o[3], o[4], o[5], o[6]];
    let k = 0; for (let i = 1; i < 4; i++) if (light[i] > light[k]) k = i;
    this.lastOut = [steer, o[1], o[2], 0, 0, 0, ...light];
    const label = (t === 'steer' ? `조향 ${steer >= 0 ? '우' : '좌'} ${Math.abs(steer).toFixed(2)}` : t === 'brake' ? `제동 ${o[2].toFixed(2)}` : `${LIGHT_KO[k]} ${(light[k] * 100).toFixed(0)}%`)
      + (mx <= 1e-8 ? ' (뚜렷한 근거 없음)' : pos ? ' (양의 기여만 표시)' : '');
    return { map, h: hw, w: hw, target: t, label, pos, out: [steer, o[1], o[2]] };
  }
}
