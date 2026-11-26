// 2a·2b단계 점검 (브라우저): ① 망원 신호 창(18×32) 직접 렌더 = 32×32 렌더의 같은 영역 ② 1단계 챔피언 → 2a 계승 직후 출력 동일
//  ③ 전문가(특권 제어)를 2단계 엄격 채점으로 주행 → 기준이 물리적으로 달성 가능한가 ④ 세대당 소요 시간 (짧은 세대)
// 사용: PORT=5175 SEEDS=12 node tests/evo-stage2-check.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1200, height: 800 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch {} });
  await p.goto(`http://localhost:${process.env.PORT || 5175}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  const r = await p.evaluate(async (NS) => {
    lab.paused = true;
    const T = await import('/src/ai/evoTrainer.js'), B = await import('/src/ai/evoBrain.js'), X = await import('/src/agents/expert.js'), S = await import('/src/ai/scenarios.js');
    const out = {};
    // ① 크롭 렌더 동일성
    const v = lab.view, ego = lab.world.ego;
    v.sync(lab.world);
    const full = v.renderSensorCamera(ego, null, false).slice();
    const W = B.TELE_WIN, cr = v.renderSensorCamera(ego, new Uint8Array(full.length), { crop: [W.r0, W.c0, W.h, W.w] });
    let maxd = 0, n = 0;
    for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) for (let c = 0; c < 3; c++) { const i = 64 * 64 * 3 + ((W.r0 + y) * 32 + W.c0 + x) * 3 + c; maxd = Math.max(maxd, Math.abs(full[i] - cr[i])); n++; }
    out.cropMaxDiff = maxd; out.cropPixels = n / 3;
    // ② 계승 직후 출력 동일
    await lab.startStage2FromChampion();
    const champ = B.brainFromJSON(await (await fetch('evo/stage1-champion-gen730.json')).json());
    const g = T.makeGauss(9), x = new Float32Array(B.EVO_IN); for (let i = 0; i < x.length; i++) x[i] = g() * 0.5;
    for (const [a0, b0] of [S.STAGES[2].inputs].flat().filter((k) => !S.STAGES[1].inputs.includes(k)).map((k) => B.SEG[k])) for (let i = a0; i < b0; i++) x[i] = 0.5;
    const a1 = new B.EvoBrain(champ, S.STAGES[1].inputs).forward(x).slice(), a2 = new B.EvoBrain(lab.evo.theta, S.STAGES[2].inputs).forward(x).slice();
    out.inherit = { stage: lab.evo.stage, maxDiff: Math.max(...a1.map((v1, i) => Math.abs(v1 - a2[i]))), active: lab.evo.idx.length };
    // ③④ 전문가 기준선 (2a·2b 엄격 채점, 검증 시드와 같은 생성 규칙). 녹색 직후 풀 가속 (1.5초·3m/s 기준이 물리적으로 가능한지)
    out.expert = {};
    for (const stg of [2, 3]) {
      const rs = [];
      for (let k = 0; k < NS; k++) {
        const ep = new T.EvoEpisode(new Float32Array(B.paramCount()), (910001 + k * 18 + stg * 1000003) >>> 0, stg, lab.view);
        ep.brain.act = () => { const a = X.expertAction(ep.world, ep.ego); const go = ep.sig.greenT !== null && a.throttle > 0.15; return { steer: a.steer, throttle: go ? 1 : a.throttle, brake: go ? 0 : a.brake }; };
        const t0 = performance.now(); while (!ep.run(60)); const rr = ep.result(); rr.wall = (performance.now() - t0) / 1000; rs.push(rr);
      }
      const sm = T.summarize(rs);
      out.expert[S.STAGES[stg].label] = { deaths: sm.deaths, laneErrCm: +sm.laneErrCm.toFixed(1), stopDist: sm.stopDistMean, stopN: sm.stopN, reaction: sm.reactionMean, turnsOk: sm.turnsOk, simPerWall: +(rs.reduce((s2, q) => s2 + q.time, 0) / rs.reduce((s2, q) => s2 + q.wall, 0)).toFixed(1), grad: T.graduationCheck(stg, sm).items.map((i) => `${i.ok ? 'O' : 'X'} ${i.k} ${i.v === null ? '-' : (+i.v).toFixed(2)}`) };
    }
    // ④ 1단계 챔피언 계승 모델로 2단계 세대 1개 시간 (개체 6 × 시나리오 2, 검증 축소)
    const { CONFIG } = await import('/src/config.js');
    // ⑤ 모바일 경량 모드 2a단계 세대 시간 (개체 24 · 시나리오 1 · 검증 4)
    window.__CONFIG.evo.mobileLite = true;   // 앱이 쓰는 설정 객체 (개발 서버 모듈 사본 차이 방지)
    if (window.__CONFIG !== CONFIG) out.configCopyMismatch = true;
    lab.evo.running = true;
    const gens = [];
    for (let i = 0; i < 2; i++) { const t1 = performance.now(); const rec = await lab.evo.generation(); gens.push({ sec: +((performance.now() - t1) / 1000).toFixed(1), simSec: rec.simSec, deaths: rec.deaths, valDist: Math.round(rec.vm.dist) }); }
    lab.evo.running = false;
    out.liteGen = { eff: { pop: lab.evo.eff.population, scn: lab.evo.eff.scenarios, val: lab.evo.eff.valSeeds.length }, episodes: lab.evo.eff.population * lab.evo.eff.scenarios + 2 * lab.evo.eff.valSeeds.length, gens };
    return out;
  }, Number(process.env.SEEDS || 12));
  console.log(JSON.stringify(r, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
