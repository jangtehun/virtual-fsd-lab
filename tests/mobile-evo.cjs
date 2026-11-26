// 모바일(iPhone 15 Pro 에뮬레이션) 배포 빌드 점검: 하위 경로 로드 · 경량 모드 자동 켜짐 · 2단계 시작 · 경량 세대 · IndexedDB 자동 저장 · Wake Lock 요청
// 사용: URL=http://localhost:8088/virtual-fsd-lab/ GENS=2 node tests/mobile-evo.cjs
const { chromium, devices } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const ctx = await b.newContext({ ...devices['iPhone 15 Pro'] });
  await ctx.addInitScript(() => {
    // 헤드리스에는 Wake Lock이 없을 수 있음 → 호출 여부만 기록하는 대역
    window.__wl = { req: 0, rel: 0 };
    if (!('wakeLock' in navigator)) Object.defineProperty(navigator, 'wakeLock', { value: { request: async () => { window.__wl.req++; const s = new EventTarget(); s.release = async () => { window.__wl.rel++; s.dispatchEvent(new Event('release')); }; return s; } } });
  });
  const p = await ctx.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(process.env.URL || 'http://localhost:8088/virtual-fsd-lab/');
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 180000 });
  const ui = await p.evaluate(() => ({ lite: window.__CONFIG.evo.mobileLite, eff: lab.evo.eff, w: innerWidth, h: innerHeight, liteBox: !!document.getElementById('evoLite') && document.getElementById('evoLite').checked, scrollW: document.documentElement.scrollWidth }));
  console.log('초기', JSON.stringify(ui));
  await p.evaluate(async () => { await lab.startStage2FromChampion(); });
  console.log('2a단계', JSON.stringify(await p.evaluate(() => ({ stage: lab.evo.stage, label: lab.evo.stageInfo.label, active: lab.evo.idx.length, eff: lab.evo.eff }))));
  const GENS = Number(process.env.GENS || 2);
  const t0 = Date.now();
  await p.evaluate(() => lab.startEvolution());
  await p.waitForFunction((g) => lab.evo.gen >= g, GENS, { timeout: 3600000, polling: 2000 });
  const sec = (Date.now() - t0) / 1000;
  await p.evaluate(() => lab.pauseEvolution());
  await p.waitForTimeout(1500);
  const st2 = await p.evaluate(async (G) => {
    const saved = await new Promise((ok) => { const r = indexedDB.open('vfsd-lab'); r.onsuccess = () => { const q = r.result.transaction('kv', 'readonly').objectStore('kv').get('evo-state'); q.onsuccess = () => ok(q.result ? { gen: q.result.gen, stage: q.result.stage, kb: Math.round(JSON.stringify(q.result).length / 1024) } : null); q.onerror = () => ok('err'); }; r.onerror = () => ok('open err'); });
    return { gen: lab.evo.gen, hist: lab.evo.history.slice(-G).map((h) => ({ gen: h.gen, sec: h.sec, simSec: h.simSec, deaths: h.deaths, vmDist: Math.round(h.vm.dist) })), saved, wl: window.__wl, mode: lab.mode, paused: lab.evo.paused };
  }, GENS);
  console.log(`경량 ${GENS}세대 실제 ${sec.toFixed(0)}초`, JSON.stringify(st2));
  await p.screenshot({ path: '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad/mobile-evo.png' });
  console.log('오류:', errs.length ? errs.slice(0, 4) : '없음');
  await b.close();
})();
