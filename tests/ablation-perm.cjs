// ablation-exp.cjs가 만든 모델 버전 전부에 대해 특징 순열 중요도를 측정
//  - 각 모델은 학습 때와 같은 입력 가림 설정으로 평가
//  - "제동 출력이 어느 입력에 의존하는가"를 모델별로 비교 (지름길 학습 여부 판정)
const { chromium } = require('playwright');
const fs = require('fs');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const SET = process.env.SET || 'ablation';
(async () => {
  const ctx = await chromium.launchPersistentContext(SP + (SET === 'map' ? '/profile-map' : SET === 'v2' ? '/profile-v2' : '/profile-ablate'), { viewport: { width: 1200, height: 800 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = ctx.pages()[0] || await ctx.newPage();
  await p.goto(`http://localhost:${process.env.PORT || 5173}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.evaluate(() => { lab.saliency.on = false; lab.paused = true; });
  // 모델 버전 = 실험 순서 (ablation-exp.cjs가 처음 프로필에서 순서대로 학습·저장)
  // [이름, 버전, 학습 시 실제 가림, 저장 메모] (v11·v12는 구 모듈 캐시로 가림이 적용되지 않은 실행)
  const order = [['base', 6, [], 'base'], ['noSteer', 7, ['steerHist'], 'steerHist'], ['noGPS', 8, ['gpsAbs'], 'gpsAbs'], ['noBoth', 9, ['steerHist', 'gpsAbs'], 'steerHist+gpsAbs'],
    ['base2', 10, [], 'base'], ['base3', 11, [], 'accelHist'], ['noSteer2', 12, ['steerHist'], 'steerHist+accelHist'], ['noAccel', 13, ['accelHist'], 'accelHist'], ['noAccel2', 14, ['accelHist'], 'accelHist']]
    .map(([n, v, g, note]) => [n, v, g, 'ablation ' + note]);
  // 2단계: 제동 BCE (v15~)
  const FIX = [['bceNoAccel', 15, ['accelHist'], 'fix bce accelHist'], ['bceAccel', 16, [], 'fix bce base'], ['bceNoAccel2', 17, ['accelHist'], 'fix bce accelHist'], ['bceAccel2', 18, [], 'fix bce base'], ['bceNoAccel3', 19, ['accelHist'], 'fix bce accelHist']];
  // 4단계: 지도 전방 정보 (profile-map, 버전 1~6: mapOn, mapOff, mapOn2, mapOff2, mapOn3, mapOff3)
  const MAP = [1, 2, 3].flatMap((k) => [[`mapOn${k > 1 ? k : ''}`, 2 * k - 1, ['accelHist'], 'map bce accelHist'], [`mapOff${k > 1 ? k : ''}`, 2 * k, ['accelHist', 'mapHorizon'], 'map bce accelHist+mapHorizon']]);
  const V2 = [['v2', 1, ['accelHist'], 'v2 bce accelHist'], ['v2_2', 2, ['accelHist'], 'v2 bce accelHist'], ['v2_3', 3, ['accelHist'], 'v2 bce accelHist']];
  const list = SET === 'v2' ? V2 : SET === 'map' ? MAP : SET === 'fix' ? FIX : order;
  const out = {};
  for (let i = 0; i < list.length; i++) {
    const [name, version, groups, note] = list[i];
    const r = await p.evaluate(async ([ver, groups, note]) => {
      const ab = await import('/src/ml/ablation.js');
      const { evaluateLoss } = await import('/src/ml/trainer.js');
      const { CONFIG } = await import('/src/config.js');
      const { RANGING_IN, STATE_N, STACK, VEC_N } = await import('/src/sensors/sensorSuite.js');
      await lab.loadAIVersion(ver);
      if (lab.aiVersion !== ver) return { err: 'load failed ' + ver };
      const meta = (await lab.listVersions('ai')).find((m) => m.version === ver);
      const want = note;
      if (!meta || meta.note !== want) return { err: `버전 ${ver} 메모 불일치: ${meta && meta.note} ≠ ${want}` };
      ab.setInputAblation(groups);
      const val = lab.aiDS.splitIndices().val, sw = CONFIG.train.steerLossWeight;
      const stIdx = (js) => { const o = []; for (const j of js) for (let k = 0; k < STACK; k++) o.push(RANGING_IN + k * STATE_N + j); return o; };
      const G = { camera: 'img', ranging: Array.from({ length: RANGING_IN }, (_, i) => i), speed: stIdx([0]), steerHist: stIdx([1]), yawRate: stIdx([2]), accel: stIdx([3]), latAccel: stIdx([4]), gpsAbs: stIdx([5, 6]), route: stIdx([7, 8, 9, 10, 11]), navCmd: stIdx([12, 13, 14, 15, 16]), mapStop: stIdx([17]), mapCurve: stIdx([18]) };
      if (lab.aiModel.inputs.length === 4) G.tele = 'tele';
      let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
      const perm = (n) => { const a = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
      const ev = (perturb) => evaluateLoss(lab.aiModel, 'ai', lab.aiDS, val, sw, { maxSamples: 100000, perturb });
      const base = await ev(null);
      const res = { base: { steer: base.steerMSE, thr: base.throttleMSE, brake: base.brakeMSE, brakePredStd: base.brakePredStd, brakeLabelStd: base.brakeLabelStd, brakePredMean: base.brakePredMean, brakeLabelMean: base.brakeLabelMean } };
      for (const [g, idx] of Object.entries(G)) {
        seed = 7;
        const e = await ev((buf, n) => {
          const pi = perm(n);
          if (idx === 'tele') { const sz = buf.tele.length / buf.w.length, c = buf.tele.slice(0, n * sz); for (let b = 0; b < n; b++) buf.tele.set(c.subarray(pi[b] * sz, pi[b] * sz + sz), b * sz); }
          else if (idx === 'img') { const sz = buf.img.length / buf.w.length, c = buf.img.slice(0, n * sz); for (let b = 0; b < n; b++) buf.img.set(c.subarray(pi[b] * sz, pi[b] * sz + sz), b * sz); }
          else { const c = buf.vec.slice(0, n * VEC_N); for (let b = 0; b < n; b++) for (const q of idx) buf.vec[b * VEC_N + q] = c[pi[b] * VEC_N + q]; }
          ab.maskVecInPlace(buf.vec, n);           // 가린 특징은 계속 0으로
        });
        res[g] = { steer: +(e.steerMSE / base.steerMSE).toFixed(2), thr: +(e.throttleMSE / base.throttleMSE).toFixed(2), brake: +(e.brakeMSE / base.brakeMSE).toFixed(2) };
      }
      ab.setInputAblation([]);
      return res;
    }, [version, groups, note]);   // 1~5는 소규모 시험 실행에서 만든 모델
    out[name] = r;
    console.log(name, JSON.stringify(r));
  }
  fs.writeFileSync(`${SP}/${SET}-perm.json`, JSON.stringify(out, null, 1));
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
