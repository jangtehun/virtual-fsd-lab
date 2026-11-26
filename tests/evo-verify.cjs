// 자가진화 결과 검증: 행운/꼼수 vs 실제 학습
//  1) 처음 보는 시드 N개에서 세대0(무학습) · 최종 평균 θ · 챔피언 비교 (훈련과 같은 에피소드 규칙)
//  2) 센서 가리기: 카메라 / LiDAR·Radar / 속도·회전 명령 / 전체 상수 입력 → 성능이 떨어지면 그 센서에 반응하는 것
//  3) 반응성: 조향 출력과 실제 차선 오차·헤딩 오차의 상관, 적색 신호 접근 시 행동
// 사용: PROFILE=profile-evo2 PORT=5175 SEEDS=10 OUT=evo-verify.json node tests/evo-verify.cjs
const { chromium } = require('playwright');
const fs = require('fs');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PORT = process.env.PORT || 5175, PROFILE = process.env.PROFILE || 'profile-evo2', NS = Number(process.env.SEEDS || 10);
const OUT = `${SP}/${process.env.OUT || 'evo-verify.json'}`;
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
(async () => {
  const ctx = await chromium.launchPersistentContext(`${SP}/${PROFILE}`, { viewport: { width: 1400, height: 900 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  await ctx.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch { /* */ } });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3 && lab.evo.gen > 0, null, { timeout: 120000 });
  log('복원된 세대', await p.evaluate(() => [lab.evo.gen, lab.evo.champion && lab.evo.champion.gen]));
  const seeds = Array.from({ length: NS }, (_, k) => 900001 + k * 7919);
  const res = await p.evaluate(async (seeds) => {
    lab.paused = true; lab.setMode('evolve'); lab.paused = true;   // 메인 시뮬 정지 (센서 난수열 독점)
    const T = await import('/src/ai/evoTrainer.js'); const B = await import('/src/ai/evoBrain.js');
    const { CONFIG } = await import('/src/config.js'); const { nextSignal } = await import('/src/agents/expert.js');
    const CAM = B.EVO_CAM_N, RN = B.EVO_RANGING_N;
    const pol = { gen0: B.EvoBrain.randomParams(T.makeGauss(CONFIG.evo.initSeed)), final: lab.evo.theta.slice(), champion: lab.evo.champion.params.slice() };
    const masks = {
      none: null,
      noCamera: (x) => { for (let i = 0; i < CAM; i++) x[i] = 0.35; },                       // 카메라 = 평균 회색 고정
      noRanging: (x) => { for (let i = 0; i < RN; i++) x[CAM + i] = i < 28 ? 1 : 0; },        // LiDAR 최대거리·Radar 비어 있음
      noSpeedNav: (x) => { x[CAM + RN] = 0.5; x[CAM + RN + 1] = 0; },                         // 속도·회전 명령 고정
      allConst: (x) => { for (let i = 0; i < CAM; i++) x[i] = 0.35; for (let i = 0; i < RN; i++) x[CAM + i] = i < 28 ? 1 : 0; x[CAM + RN] = 0.5; x[CAM + RN + 1] = 0; },
    };
    const corr = (a, b) => { const n = a.length; if (n < 3) return null; const ma = a.reduce((s, x) => s + x, 0) / n, mb = b.reduce((s, x) => s + x, 0) / n; let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; } return sab / Math.sqrt(saa * sbb + 1e-12); };
    const run = (params, mask, sd, trace) => {
      const ep = new T.EvoEpisode(params, sd, lab.view);
      const act = ep.brain.act.bind(ep.brain);
      const tr = { lane: [], head: [], steer: [], v: [], red: [] };
      ep.brain.act = (x) => {
        if (mask) mask(x);
        const a = act(x);
        if (trace) {
          const e = ep.ego, w = ep.world, net = w.network;
          if (!net.isConnector(e.route.path) && e.lcDir === 0 && e.v > 1) {
            const pt = net.path(e.route.path).pointAt(e.s);
            const tg = e.route.dir < 0 ? pt.heading + Math.PI : pt.heading;
            let he = e.h - tg; while (he > Math.PI) he -= 2 * Math.PI; while (he < -Math.PI) he += 2 * Math.PI;
            // 차선 오차: 진행 방향 오른쪽 + (d는 경로 우측 법선 기준 → 역방향이면 부호 반전)
            tr.lane.push((e.d - e.refOffset) * e.route.dir); tr.head.push(he); tr.steer.push(a.steer);
          }
          tr.v.push(e.v);
          const sig = nextSignal(w, e);
          if (sig && sig.state === 'red' && sig.stopDist > -1 && sig.stopDist < 30) tr.red.push({ d: sig.stopDist, v: e.v, brake: a.brake, thr: a.throttle });
        }
        return a;
      };
      while (!ep.run(30));
      const r = ep.result();
      if (trace) {
        r.corrLaneSteer = corr(tr.lane, tr.steer); r.corrHeadSteer = corr(tr.head, tr.steer);
        r.meanAbsLane = tr.lane.length ? tr.lane.reduce((s, x) => s + Math.abs(x), 0) / tr.lane.length : null;
        r.meanV = tr.v.reduce((s, x) => s + x, 0) / tr.v.length; r.nLane = tr.lane.length;
        r.red = tr.red.length ? { n: tr.red.length, vNear: tr.red.filter((q) => q.d < 12).map((q) => q.v), brakeMean: tr.red.reduce((s, q) => s + q.brake, 0) / tr.red.length } : null;
        r.laneSeries = tr.lane.length > 30 ? { lane: tr.lane, head: tr.head, steer: tr.steer } : null;
      }
      return r;
    };
    const out = { seeds, runs: {} };
    for (const [pn, prm] of Object.entries(pol)) for (const [mn, mk] of Object.entries(masks)) {
      if (pn === 'gen0' && mn !== 'none') continue;
      const key = `${pn}|${mn}`;
      out.runs[key] = seeds.map((sd) => { const r = run(prm, mk, sd, mn === 'none'); if (!(pn === 'final' && sd === seeds[0])) delete r.laneSeries; return r; });
      console.log('[v]', key, out.runs[key].map((r) => `${r.dist.toFixed(0)}m/${r.death}`).join(' '));
    }
    return out;
  }, seeds);
  fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
  log('저장', OUT, '오류:', errs.length ? errs.slice(0, 3) : '없음');
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
