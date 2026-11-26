// 1단계 실험: 지름길 입력(조향각 이력, 절대 GPS) 의존도 측정
//  A) 기준 모델의 특징 순열 중요도 (검증 데이터에서 특징 그룹을 샘플 간에 섞었을 때 손실 증가량)
//  B) 입력 제거 재학습: 같은 데이터·같은 에포크로 처음부터 학습 → 오프라인 지표 + 폐루프 벤치마크(여러 시드)
//  기준 모델은 2번 학습해 "학습 랜덤성에 의한 차이"(잡음 수준)를 같이 측정한다.
// 사용: node tests/ablation-exp.cjs [frames=6000] [epochs=8] [benchSeeds=5]
const { chromium } = require('playwright');
const fs = require('fs');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const FRAMES = Number(process.argv[2] || 6000), EPOCHS = Number(process.argv[3] || 8), NSEEDS = Number(process.argv[4] || 5);
// SET=fix: 2단계(제동 BCE + 가속도 차단) 비교 실험 → fix-result.json
const SET = process.env.SET || 'ablation';
// SET=accel: 3단계(종방향 출력 = 원하는 가속도 + 고정 페달 변환) → accel-result.json
const OUT = `${SP}/${SET === 'ablation' ? 'ablation' : SET}-result.json`;
// SET=map: 4단계(지도 전방 정보: 정지선 거리·커브 권장속도 입력) — 상태 차원이 바뀌어 새 데이터 수집
// SET=v2: 5단계(DART 복귀 수집 + 망원 카메라 + 최적 체크포인트·증강 + 미래 조향) — 새 데이터 형식이라 새 프로필에서 수집
// SET=v2fix: 같은 v2 데이터, 조향각 이력(steerHist)도 차단 — v2 모델이 DART 복귀 구간에서 조향각 이력을 베낀 것(×6~10) 확인 후
const PROFILE = SET === 'accel' ? 'profile-accel' : SET === 'map' ? 'profile-map' : SET === 'v2' || SET === 'v2fix' || SET === 'p2' || SET === 'notele' || SET === 'nodart' ? 'profile-v2' : 'profile-ablate';
// Phase 2: LiDAR 노이즈 0.004 + 미래 조향 타깃 제거(가중치 0·블렌딩 0) + 조향각 이력 차단, 망원·최적 체크포인트 유지
const P2_VARIANTS = [1, 2].map((k) => ({ name: `p2${k > 1 ? '_' + k : ''}`, groups: ['accelHist', 'steerHist'], loss: 'bce' }));
// 망원 분리: Phase 2와 완전히 같은 조건(데이터·손실·클래스 가중치·최적 체크포인트·8에폭)에서 망원 카메라 입력 가지만 제거
const NOTELE_VARIANTS = [1, 2].map((k) => ({ name: `notele${k > 1 ? '_' + k : ''}`, groups: ['accelHist', 'steerHist'], loss: 'bce', tele: false }));
// DART 분리: Phase 2와 같은 조건(망원 유지)에서 DART 복귀 샘플(가중치 2.5)을 학습·검증 배치에서 완전히 제외
const NODART_VARIANTS = [1, 2].map((k) => ({ name: `nodart${k > 1 ? '_' + k : ''}`, groups: ['accelHist', 'steerHist'], loss: 'bce', dartW: 0 }));
const V2FIX_VARIANTS = [1, 2, 3].map((k) => ({ name: `v2fix${k > 1 ? '_' + k : ''}`, groups: ['accelHist', 'steerHist'], loss: 'bce' }));
const PORT = process.env.PORT || 5173;
const V2_VARIANTS = [1, 2, 3].map((k) => ({ name: `v2${k > 1 ? '_' + k : ''}`, groups: ['accelHist'], loss: 'bce' }));
const MAP_VARIANTS = [1, 2, 3].flatMap((k) => [
  { name: `mapOn${k > 1 ? k : ''}`, groups: ['accelHist'], loss: 'bce' },                 // 새 기본
  { name: `mapOff${k > 1 ? k : ''}`, groups: ['accelHist', 'mapHorizon'], loss: 'bce' },  // 같은 데이터, 지도 특징만 가림
]);
const ACCEL_VARIANTS = [1, 2, 3].map((k) => ({ name: `accelOut${k > 1 ? k : ''}`, groups: ['accelHist'], loss: 'accel', longi: 'accel' }));
const FIX_VARIANTS = [
  { name: 'bceNoAccel', groups: ['accelHist'], loss: 'bce' },     // 새 기본 설정
  { name: 'bceAccel', groups: [], loss: 'bce' },                  // 제동 손실만 수정
  { name: 'bceNoAccel2', groups: ['accelHist'], loss: 'bce' },
  { name: 'bceAccel2', groups: [], loss: 'bce' },
  { name: 'bceNoAccel3', groups: ['accelHist'], loss: 'bce' },
];
const ABL_VARIANTS = [
  { name: 'base', groups: [] },
  { name: 'noSteer', groups: ['steerHist'] },
  { name: 'noGPS', groups: ['gpsAbs'] },
  { name: 'noBoth', groups: ['steerHist', 'gpsAbs'] },
  { name: 'base2', groups: [] },
  // 1차 결과에서 발견: 제동 출력이 IMU 종가속도(직전 제동의 결과)에 크게 의존 → 추가 검증
  { name: 'noAccel', groups: ['accelHist'] },
  { name: 'noAccel2', groups: ['accelHist'] },
];
const VARIANTS = (SET === 'nodart' ? NODART_VARIANTS : SET === 'notele' ? NOTELE_VARIANTS : SET === 'p2' ? P2_VARIANTS : SET === 'v2fix' ? V2FIX_VARIANTS : SET === 'v2' ? V2_VARIANTS : SET === 'map' ? MAP_VARIANTS : SET === 'accel' ? ACCEL_VARIANTS : SET === 'fix' ? FIX_VARIANTS : ABL_VARIANTS.map((v) => ({ ...v, loss: 'mse' })))
  .map((v) => ({ longi: 'pedals', ...v }));
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

(async () => {
  const res = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')) : { frames: FRAMES, epochs: EPOCHS, seeds: NSEEDS, variants: {} };
  const save = () => fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
  const ctx = await chromium.launchPersistentContext(SP + '/' + PROFILE, { viewport: { width: 1400, height: 900 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  await ctx.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch { /* */ } });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = [];
  p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  const ev = (f, a) => p.evaluate(f, a);
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.waitForTimeout(2000);
  await ev(() => { lab.saliency.on = false; lab.settings.fromScratch = true; });

  // 1) 전문가 데이터 수집 (DART 포함, 저장해 두어 재실행 시 재사용)
  let have = await ev(() => lab.aiDS.count);
  log('데이터:', have);
  if (have < FRAMES) {
    await ev((n) => { lab.timeScale = 8; lab.settings.collectTarget = n; lab.setMode('collect'); }, FRAMES);
    await p.waitForFunction((n) => lab.aiDS.count >= n, FRAMES, { timeout: 3 * 3600000, polling: 3000 });
    await ev(async () => { lab.setMode('expert'); await lab.aiDS.save(); });
    have = await ev(() => lab.aiDS.count);
    log('수집 완료:', have);
  }
  res.dataset = await ev(() => ({ count: lab.aiDS.count, dartStats: lab.dartStats, sources: lab.aiDS.sourceCounts(), split: (() => { const s = lab.aiDS.splitIndices(); return { train: s.train.length, val: s.val.length }; })() }));
  save();

  for (const v of VARIANTS) {
    if (res.variants[v.name] && res.variants[v.name].bench) { log(v.name, '이미 완료 → 건너뜀'); continue; }
    log(`=== ${v.name} [${v.groups.join(',') || '가림 없음'}] 학습 시작`);
    const t0 = Date.now();
    const r = await ev(async ([groups, epochs, isBase, loss, set, longi, tele, dartW]) => {
      const ab = await import('/src/ml/ablation.js');
      const { evaluateLoss } = await import('/src/ml/trainer.js');
      const { CONFIG } = await import('/src/config.js');
      const { rng } = await import('/src/util/math.js');
      const { RANGING_IN, STATE_N, STACK, VEC_N } = await import('/src/sensors/sensorSuite.js');
      if (CONFIG !== window.__CONFIG) throw new Error('테스트가 앱과 다른 모듈 사본을 사용 (개발 서버 재시작 필요)');
      CONFIG.train.longitudinal = longi;          // 처음부터 학습하는 새 모델의 종방향 구조
      if (loss !== 'accel') CONFIG.train.pedalLoss = loss;
      CONFIG.train.teleInput = tele !== false;
      CONFIG.train.dartTrainWeight = dartW ?? null;
      if ((set === 'p2' || set === 'notele' || set === 'nodart') && (CONFIG.train.rangingNoise !== 0.004 || CONFIG.train.futureSteerWeight !== 0 || CONFIG.train.steerBlend !== 0)) throw new Error('Phase 2 설정 미적용: ' + JSON.stringify({ n: CONFIG.train.rangingNoise, f: CONFIG.train.futureSteerWeight, b: CONFIG.train.steerBlend }));
      rng.setState(12345);                       // 셔플 순서 고정 (가중치 초기화는 무작위)
      lab.setMode('expert');
      await lab.trainAI(epochs, `${set === 'ablation' ? 'ablation' : set + ' ' + loss} ${groups.join('+') || 'base'}`, { blockedInputs: groups });
      if (lab.aiModel.inputs.length !== (tele === false ? 3 : 4)) throw new Error('망원 입력 설정 미적용: 입력 ' + lab.aiModel.inputs.length + '개');
      CONFIG.train.teleInput = true;
      const applied = ab.getInputAblation();
      const meta = (await lab.listVersions('ai')).find((m) => m.version === lab.aiVersion);
      if (!meta || JSON.stringify(meta.blockedInputs || []) !== JSON.stringify(groups) || (meta.longitudinal || 'pedals') !== longi) throw new Error(`저장된 모델 설정 불일치: ${JSON.stringify(meta && { b: meta.blockedInputs, l: meta.longitudinal })}`);
      if (applied.length !== groups.length) throw new Error('가림 그룹 미적용(구 모듈?): ' + groups.join(',') + ' → ' + applied.join(','));
      const hist = lab.state.lossHistory.filter((h) => h.model === 'ai').slice(-epochs).map((h) => ({ train: +h.train.toFixed(4), val: +h.val.toFixed(4), valCtrl: +h.valCtrl.toFixed(4) }));
      const val = lab.aiDS.withoutDart(lab.aiDS.splitIndices().val);
      const dartCount = (() => { let n = 0; for (let i = 0; i < lab.aiDS.count; i++) if (lab.aiDS.isDart(i)) n++; return n; })();
      const nTrainUsed = lab.aiDS.withoutDart(lab.aiDS.splitIndices().train).length;
      CONFIG.train.dartTrainWeight = null;
      const sw = CONFIG.train.steerLossWeight;
      const evalWith = async (perturb) => { rng.setState(999); return evaluateLoss(lab.aiModel, 'ai', lab.aiDS, val, sw, { maxSamples: 100000, perturb }); };
      const base = await evalWith(null);
      const out = { hist, offline: base, bestEpoch: meta.bestEpoch ?? null, restoredFrom: meta.restoredFrom ?? null, inputs: lab.aiModel.inputs.length, params: lab.aiModel.countParams(), dartCount, nTrainUsed, nValUsed: val.length };
      if (isBase) {
        // 특징 순열 중요도: 그룹 특징을 배치 안 샘플끼리 섞음 (분포는 유지, 해당 샘플과의 대응만 깨뜨림)
        const stIdx = (js) => { const o = []; for (const j of js) for (let k = 0; k < STACK; k++) o.push(RANGING_IN + k * STATE_N + j); return o; };
        const groupsP = {
          camera: 'img', ranging: Array.from({ length: RANGING_IN }, (_, i) => i),
          steerHist: stIdx([1]), gpsAbs: stIdx([5, 6]), speed: stIdx([0]), yawAcc: stIdx([2, 3, 4]),
          routeBearing: stIdx([7, 8, 9, 10, 11]), navCmd: stIdx([12, 13, 14, 15, 16]),
        };
        const perm = (n) => { const a = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
        out.perm = {};
        for (const [g, idx] of Object.entries(groupsP)) {
          const runs = [];
          for (let rep = 0; rep < 2; rep++) {
            const e = await evalWith((buf, n) => {
              const pi = perm(n);
              if (idx === 'img') {
                const sz = buf.img.length / buf.w.length, copy = buf.img.slice(0, n * sz);
                for (let b = 0; b < n; b++) buf.img.set(copy.subarray(pi[b] * sz, pi[b] * sz + sz), b * sz);
              } else {
                const copy = buf.vec.slice(0, n * VEC_N);
                for (let b = 0; b < n; b++) for (const i of idx) buf.vec[b * VEC_N + i] = copy[pi[b] * VEC_N + i];
              }
            });
            runs.push(e);
          }
          const m = (k) => runs.reduce((s, e) => s + e[k], 0) / runs.length;
          out.perm[g] = { ctrl: m('ctrl'), steerMSE: m('steerMSE'), brakeMSE: m('brakeMSE'), lightAcc: m('lightAcc'), laneMAE: m('laneMAE') };
        }
      }
      return out;
    }, [v.groups, EPOCHS, v.name === 'base', v.loss, SET, v.longi, v.tele, v.dartW]);
    r.trainSec = Math.round((Date.now() - t0) / 1000);
    log(v.name, '학습', r.trainSec + 's', '오프라인', { ctrl: r.offline.ctrl.toFixed(4), steer: r.offline.steerMSE.toFixed(4), brake: r.offline.brakeMSE.toFixed(4), light: (r.offline.lightAcc * 100).toFixed(1) + '%', accelR2: r.offline.accelR2 && r.offline.accelR2.toFixed(3), accelRMSE: r.offline.accelRMSE && r.offline.accelRMSE.toFixed(2) });
    res.variants[v.name] = { groups: v.groups, loss: v.loss, longi: v.longi, ...r };
    save();

    // 폐루프 벤치마크: 여러 고정 시드 (가림 설정은 추론에도 그대로 적용)
    // Phase 2: 같은 모델을 hybrid → end2end 순으로 평가 (bench = end2end, bench_hybrid = hybrid)
    for (const lat of SET === 'p2' || SET === 'notele' || SET === 'nodart' ? ['hybrid', 'end2end'] : [null]) {
    const bench = [];
    for (let k = 0; k < NSEEDS; k++) {
      const seed = 20261124 + k * 7919;
      const b = await ev(async ([sd, lat]) => {
        const { CONFIG } = await import('/src/config.js');
        if (lat) CONFIG.control.lateral = lat;
        CONFIG.eval.seed = sd; lab.timeScale = 8; lab.lastBench = null;
        lab.startBenchmark();
        await new Promise((ok) => { const id = setInterval(() => { if (lab.mode !== 'bench') { clearInterval(id); ok(); } }, 500); });
        return lab.lastBench;
      }, [seed, lat]);
      bench.push(b);
      log(`  bench${lat ? '[' + lat + ']' : ''} seed${k}: 거리 ${b.distance.toFixed(0)}m 차선오차 ${b.laneErrMean == null ? '-' : (b.laneErrMean * 100).toFixed(0) + 'cm'} 충돌 ${b.collisions} 이탈 ${b.offroads} 차선 ${b.laneDepartures} 신호 ${b.redLights} 회전 ${b.turnsOk}/${b.turnsOk + b.missedTurns} 정지 ${b.stalls} 차선유지 ${(b.laneKeep * 100).toFixed(0)}%`);
    }
    res.variants[v.name][lat === 'hybrid' ? 'bench_hybrid' : 'bench'] = bench;
    save();
    }
  }
  await ev(async () => { (await import('/src/ml/ablation.js')).setInputAblation([]); const { CONFIG } = await import('/src/config.js'); CONFIG.eval.seed = 20261124; CONFIG.train.pedalLoss = 'bce'; CONFIG.train.longitudinal = 'pedals'; });
  res.errors = errs.slice(0, 10);
  save();
  log('완료. 오류:', errs.length ? errs.slice(0, 5) : '없음');
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
