// 2단계 점검 (브라우저): ① 망원 12×12 직접 렌더 = 32×32 렌더의 크롭 ② 1단계 챔피언 계승 직후 출력 동일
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
    const cr = v.renderSensorCamera(ego, new Uint8Array(full.length), { crop: [B.TELE_CROP_R0, B.TELE_CROP_C0, B.TELE_CROP] });
    let maxd = 0, n = 0;
    for (let y = 0; y < B.TELE_CROP; y++) for (let x = 0; x < B.TELE_CROP; x++) for (let c = 0; c < 3; c++) { const i = 64 * 64 * 3 + ((B.TELE_CROP_R0 + y) * 32 + B.TELE_CROP_C0 + x) * 3 + c; maxd = Math.max(maxd, Math.abs(full[i] - cr[i])); n++; }
    out.cropMaxDiff = maxd; out.cropPixels = n / 3;
    // ② 계승 직후 출력 동일
    await lab.startStage2FromChampion();
    const champ = B.brainFromJSON(await (await fetch('evo/stage1-champion-gen730.json')).json());
    const g = T.makeGauss(9), x = new Float32Array(B.EVO_IN); for (let i = 0; i < x.length; i++) x[i] = g() * 0.5;
    const a1 = new B.EvoBrain(champ, S.STAGES[1].inputs).forward(x).slice(), a2 = new B.EvoBrain(lab.evo.theta, S.STAGES[2].inputs).forward(x).slice();
    out.inherit = { stage: lab.evo.stage, maxDiff: Math.max(...a1.map((v1, i) => Math.abs(v1 - a2[i]))), active: lab.evo.idx.length };
    // ③ 전문가 기준선 (2단계 엄격 채점, 검증 시드와 같은 생성 규칙)
    const rs = [];
    for (let k = 0; k < NS; k++) {
      const ep = new T.EvoEpisode(new Float32Array(B.paramCount()), (910001 + k * 18 + 2 * 1000003) >>> 0, 2, lab.view);
      ep.brain.act = () => { const a = X.expertAction(ep.world, ep.ego); return { steer: a.steer, throttle: a.throttle, brake: a.brake }; };
      const t0 = performance.now(); while (!ep.run(60)); const rr = ep.result(); rr.wall = (performance.now() - t0) / 1000; rs.push(rr);
    }
    const sm = T.summarize(rs);
    out.expert = { deaths: sm.deaths, laneErrCm: sm.laneErrCm, stopDist: sm.stopDistMean, stopN: sm.stopN, reaction: sm.reactionMean, reactionN: sm.reactionN, scn: rs.map((q) => q.scn + ':' + q.death).join(' '), simPerWall: rs.reduce((s, q) => s + q.time, 0) / rs.reduce((s, q) => s + q.wall, 0), grad: T.graduationCheck(2, sm).items.map((i) => `${i.ok ? 'O' : 'X'} ${i.k} ${i.v === null ? '-' : (+i.v).toFixed(2)}`) };
    // ④ 1단계 챔피언 계승 모델로 2단계 세대 1개 시간 (개체 6 × 시나리오 2, 검증 축소)
    const { CONFIG } = await import('/src/config.js');
    const keep = { p: CONFIG.evo.population, s: CONFIG.evo.scenarios, v: CONFIG.evo.valSeeds };
    CONFIG.evo.population = 6; CONFIG.evo.scenarios = 2; CONFIG.evo.valSeeds = CONFIG.evo.valSeeds.slice(0, 2);
    lab.evo.running = true;
    const t1 = performance.now(); const rec = await lab.evo.generation(); const sec = (performance.now() - t1) / 1000;
    lab.evo.running = false;
    Object.assign(CONFIG.evo, { population: keep.p, scenarios: keep.s, valSeeds: keep.v });
    out.gen = { sec, episodes: 6 * 2 + 4, simSec: rec.simSec, deaths: rec.deaths, perEpisodeSim: rec.simSec / 12 };
    return out;
  }, Number(process.env.SEEDS || 12));
  console.log(JSON.stringify(r, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
