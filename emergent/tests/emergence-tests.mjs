// EMERGENT verification suite. Runs the engine code extracted from the built index.html.
// Usage: node tests/emergence-tests.mjs <A|B|C|D|E|F|P|all>   → writes tests/results/<id>.json
import fs from 'node:fs'; import vm from 'node:vm'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(HERE, 'results'); fs.mkdirSync(OUT, { recursive: true });

export function loadEngine() {
  const html = fs.readFileSync(path.join(HERE, '..', 'index.html'), 'utf8');
  const m = html.match(/<script id="engine">([\s\S]*?)<\/script>/);
  if (!m) throw new Error('engine script not found in index.html');
  const ctx = { btoa, atob, console }; vm.createContext(ctx); vm.runInContext(m[1], ctx);
  return ctx.Emergent;
}
const E = loadEngine();
const SEEDS = [11, 22, 33, 44, 55];
const MAIN_SEED = 20261212;

// ---------- stats helpers ----------
const mean = (a) => a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN;
const sd = (a) => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
function pearson(x, y) { const mx = mean(x), my = mean(y); let n = 0, dx = 0, dy = 0; for (let i = 0; i < x.length; i++) { n += (x[i] - mx) * (y[i] - my); dx += (x[i] - mx) ** 2; dy += (y[i] - my) ** 2; } return n / Math.sqrt(dx * dy); }
function rank(a) { const idx = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]); const r = new Array(a.length); let i = 0; while (i < idx.length) { let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++; for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1; i = j + 1; } return r; }
const spearman = (x, y) => pearson(rank(x), rank(y));
// deterministic permutation test (two-sided) for Spearman correlation
function permP(x, y, nPerm = 2000) {
  const r0 = Math.abs(spearman(x, y)); const rng = new E.RNG(12345); const yy = rank(y).slice(), rx = rank(x); let c = 0;
  for (let p = 0; p < nPerm; p++) { for (let i = yy.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [yy[i], yy[j]] = [yy[j], yy[i]]; } if (Math.abs(pearson(rx, yy)) >= r0) c++; }
  return (c + 1) / (nPerm + 1);
}
// Mann-Whitney U with normal approximation → two-sided p
function mannWhitney(a, b) {
  const all = a.map(v => [v, 0]).concat(b.map(v => [v, 1])); const r = rank(all.map(v => v[0]));
  let ra = 0; for (let i = 0; i < a.length; i++) ra += r[i];
  const U = ra - a.length * (a.length + 1) / 2, mu = a.length * b.length / 2, s = Math.sqrt(a.length * b.length * (a.length + b.length + 1) / 12);
  const z = (U - mu) / s; const p = 2 * (1 - normCdf(Math.abs(z)));
  return { U, z, p, effect: U / (a.length * b.length) };
}
function normCdf(z) { const t = 1 / (1 + 0.2316419 * z), d = 0.3989423 * Math.exp(-z * z / 2); return 1 - d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); }
const r3 = (v) => Math.round(v * 1000) / 1000;
function actFrac(st) { const tot = st.act.reduce((a, b) => a + b, 0) || 1; return st.act.map(v => v / tot); }
function run(seed, T, cfg, perTick) { const sim = E.createSim(seed, cfg); for (let t = 0; t < T; t++) { sim.step(); if (perTick) perTick(sim); } return sim; }
function save(id, obj) { fs.writeFileSync(path.join(OUT, id + '.json'), JSON.stringify(obj, null, 1)); console.log(`[${id}] written`); }

// ================= TEST A: autonomous survival =================
function testA() {
  const T = 30000;
  const curve = [], initAlive = []; const firstIds = new Set();
  const sim = E.createSim(MAIN_SEED); sim.agents.forEach(a => firstIds.add(a.id));
  let minPop = Infinity, decisions = 0;
  for (let t = 0; t < T; t++) {
    sim.step();
    if (sim.tick % 1000 === 0) {
      curve.push({ t: sim.tick, pop: sim.agents.length, groups: sim.groups.length, births: sim.stats.births, deaths: sim.stats.deaths, avgH: r3(mean(sim.agents.map(a => a.hunger))), avgE: r3(mean(sim.agents.map(a => a.energy))) });
      initAlive.push({ t: sim.tick, alive: sim.agents.filter(a => firstIds.has(a.id)).length });
    }
    minPop = Math.min(minPop, sim.agents.length);
  }
  for (const a of sim.agents) decisions += a.st.decisions;
  const tot = sim.stats.actTicks.reduce((a, b) => a + b, 0);
  const multi = [];
  for (let s = 1; s <= 10; s++) {
    const m = E.createSim(s); let mn = Infinity;
    for (let t = 0; t < T; t++) { m.step(); if (m.agents.length < mn) mn = m.agents.length; }
    multi.push({ seed: s, finalPop: m.agents.length, minPop: mn, births: m.stats.births, deaths: m.stats.deaths, maxGen: m.stats.maxGen, extinct: m.agents.length === 0 });
  }
  save('A', {
    seed: MAIN_SEED, ticks: T, days: T / 600, initialAgents: 40, finalPop: sim.agents.length, minPop, maxGen: sim.stats.maxGen,
    births: sim.stats.births, deaths: sim.stats.deaths, deathsBy: sim.stats.deathsBy, shares: sim.stats.shares, fights: sim.stats.fights,
    initialCohortAlive: initAlive, curve, actionShare: Object.fromEntries(E.ACT_NAMES.map((n, i) => [n, r3(sim.stats.actTicks[i] / tot)])),
    multiSeed: multi, extinctions: multi.filter(m => m.extinct).length,
  });
}

// ================= TEST B: sociability & trust =================
function testB() {
  const T = 15000;
  // B1: across-agent correlation (initial cohort, 5 seeds)
  const S = [], social = [], inGroup = [], nbr = [], follows = [];
  // B2: trust → leader choice
  let fDec = 0, fArgmax = 0, fChance = 0; const chosenTrust = [], otherTrust = [];
  let escDec = 0, escFearHigher = 0;
  for (const seed of SEEDS) {
    const sim = E.createSim(seed); sim.traceDecisions = true;
    const gs = new Map(), nb = new Map();
    sim.hook = (type, d, s) => {
      if (type !== 'decide') return;
      const a = d.a;
      if (d.action === E.FOLLOW || d.action === E.ESCAPE) {
        const n = s.neighbors(a.x, a.y, s.cfg.senseR, a);
        const list = [];
        // copy because the module scratch buffer is reused by neighbors()
        for (let i = 0; i < n; i++) list.push(s.__nb[i]);
        if (d.action === E.FOLLOW && list.length >= 2 && d.target >= 0) {
          const tv = list.map(b => { const r = a.rel.get(b.id); return { id: b.id, t: r ? r.trust : s.cfg.trust0 }; });
          const ch = tv.find(v => v.id === d.target); if (!ch) return;
          const others = tv.filter(v => v.id !== d.target);
          fDec++; chosenTrust.push(ch.t); otherTrust.push(mean(others.map(v => v.t)));
          if (ch.t >= Math.max(...others.map(v => v.t))) fArgmax++;
          fChance += 1 / tv.length;
        }
        if (d.action === E.ESCAPE && a.threatId >= 0 && list.length >= 2) {
          const fv = list.map(b => { const r = a.rel.get(b.id); return { id: b.id, f: r ? r.fear + r.rival : 0 }; });
          const th = fv.find(v => v.id === a.threatId); if (!th) return;
          escDec++; if (th.f >= mean(fv.filter(v => v.id !== a.threatId).map(v => v.f))) escFearHigher++;
        }
      }
    };
    for (let t = 0; t < T; t++) {
      sim.step();
      if (t % 100 === 0) for (const a of sim.agents) {
        if (a.gen !== 0) continue;
        const g = gs.get(a.id) || [0, 0]; g[0] += a.group > 0 ? 1 : 0; g[1]++; gs.set(a.id, g);
        let c = 0; for (const b of sim.agents) if (b !== a && (b.x - a.x) ** 2 + (b.y - a.y) ** 2 < 9) c++;
        const q = nb.get(a.id) || [0, 0]; q[0] += c; q[1]++; nb.set(a.id, q);
      }
    }
    // initial cohort agents still alive have full stats; include dead via recorded snapshots is not available → use survivors + agents alive ≥ T/3
    for (const a of sim.agents) {
      if (a.gen !== 0) continue;
      const f = actFrac(a.st); const g = gs.get(a.id), q = nb.get(a.id);
      if (!g || g[1] < 30) continue;
      S.push(a.S); social.push(f[E.FOLLOW] + f[E.SOCIAL] + f[E.SHARE]); follows.push(f[E.FOLLOW]);
      inGroup.push(g[0] / g[1]); nbr.push(q[0] / q[1]);
    }
  }
  // B3: ablations – all S low vs all S high; relationships ignored
  const abl = {};
  for (const [name, cfg, setS] of [['S=0.1', {}, 0.1], ['S=0.9', {}, 0.9], ['baseline', {}, null], ['ablateRel', { ablateRel: true }, null]]) {
    const rows = [];
    for (const seed of SEEDS) {
      const sim = E.createSim(seed, cfg); if (setS !== null) for (const a of sim.agents) a.S = setS;
      let gs = 0, ig = 0, n = 0, nn = 0;
      for (let t = 0; t < T; t++) {
        sim.step();
        if (t >= 3000 && t % 200 === 0) {
          n++; gs += sim.groups.length; ig += sim.groups.reduce((s, g) => s + g.members.length, 0) / Math.max(1, sim.agents.length);
          let dsum = 0; for (const a of sim.agents) { let md = 1e9; for (const b of sim.agents) if (b !== a) md = Math.min(md, (a.x - b.x) ** 2 + (a.y - b.y) ** 2); dsum += Math.sqrt(md); } nn += dsum / Math.max(1, sim.agents.length);
        }
      }
      const tot = sim.stats.actTicks.reduce((a, b) => a + b, 0);
      rows.push({ seed, pop: sim.agents.length, groups: gs / n, inGroup: ig / n, nearestNbr: nn / n, shares: sim.stats.shares, fights: sim.stats.fights, follow: sim.stats.actTicks[E.FOLLOW] / tot, social: sim.stats.actTicks[E.SOCIAL] / tot, formed: sim.stats.groupFormed, births: sim.stats.births });
    }
    const agg = {}; for (const k of Object.keys(rows[0])) if (k !== 'seed') agg[k] = r3(mean(rows.map(r => r[k])));
    abl[name] = { mean: agg, perSeed: rows };
  }
  save('B', {
    B1: { n: S.length, spearman_S_vs_socialActions: r3(spearman(S, social)), p_social: permP(S, social), spearman_S_vs_follow: r3(spearman(S, follows)), p_follow: permP(S, follows),
      spearman_S_vs_inGroup: r3(spearman(S, inGroup)), p_inGroup: permP(S, inGroup), spearman_S_vs_neighbors3: r3(spearman(S, nbr)), p_neighbors: permP(S, nbr),
      quartiles: quartileTable(S, { social, inGroup, nbr }) },
    B2: { followDecisions: fDec, chosenLeaderMeanTrust: r3(mean(chosenTrust)), otherCandidatesMeanTrust: r3(mean(otherTrust)), chosenIsMaxTrustRate: r3(fArgmax / fDec), chanceRate: r3(fChance / fDec),
      escapeDecisions: escDec, threatHasHigherFearRivalryRate: r3(escFearHigher / escDec) },
    B3: abl,
  });
}
function quartileTable(x, ys) {
  const idx = x.map((v, i) => i).sort((p, q) => x[p] - x[q]); const out = [];
  for (let qi = 0; qi < 4; qi++) {
    const part = idx.slice(Math.floor(qi * idx.length / 4), Math.floor((qi + 1) * idx.length / 4));
    const row = { S_range: `${r3(x[part[0]])}-${r3(x[part[part.length - 1]])}`, n: part.length };
    for (const k in ys) row[k] = r3(mean(part.map(i => ys[k][i])));
    out.push(row);
  }
  return out;
}

// ================= TEST C: food sharing → relationship =================
function testC() {
  const T = 20000, LAG = 500, WIN = 1500;
  const ev = []; // share events with control
  for (const seed of SEEDS) {
    const sim = E.createSim(seed); sim.traceDecisions = true;
    const pending = [];
    sim.hook = (type, d, s) => {
      if (type === 'share') {
        const r = s.idMap.get(d.receiver), g = s.idMap.get(d.giver); if (!r || !g) return;
        // control: nearest other neighbour of receiver that is not the giver
        const n = s.neighbors(r.x, r.y, s.cfg.senseR, r); let c = null, cd = 1e9;
        for (let i = 0; i < n; i++) { const b = s.__nb[i]; if (b.id === g.id) continue; const dd = (b.x - r.x) ** 2 + (b.y - r.y) ** 2; if (dd < cd) { cd = dd; c = b; } }
        if (!c) return;
        const rc = r.rel.get(c.id);
        const e = { seed, t: s.tick, r: r.id, g: g.id, c: c.id, before: d.before, after0: d.after,
          ctrlBefore: { trust: rc ? rc.trust : s.cfg.trust0, friend: rc ? rc.friend : 0 },
          follow: { g: 0, c: 0 }, shareBack: { g: 0, c: 0 }, compete: { g: 0, c: 0 }, social: { g: 0, c: 0 }, later: null, ctrlLater: null };
        ev.push(e); pending.push(e);
      } else if (type === 'decide') {
        for (const e of pending) {
          if (d.a.id !== e.r || s.tick > e.t + WIN || s.tick <= e.t) continue;
          const key = d.target === e.g ? 'g' : d.target === e.c ? 'c' : null; if (!key) continue;
          if (d.action === E.FOLLOW) e.follow[key]++; else if (d.action === E.SHARE) e.shareBack[key]++;
          else if (d.action === E.COMPETE) e.compete[key]++; else if (d.action === E.SOCIAL) e.social[key]++;
        }
      }
    };
    for (let t = 0; t < T; t++) {
      sim.step();
      for (let i = pending.length - 1; i >= 0; i--) {
        const e = pending[i];
        if (sim.tick === e.t + LAG) {
          const r = sim.idMap.get(e.r);
          if (r && sim.idMap.has(e.g) && sim.idMap.has(e.c)) {
            const rg = r.rel.get(e.g), rc = r.rel.get(e.c);
            e.later = { trust: rg ? rg.trust : sim.cfg.trust0, friend: rg ? rg.friend : 0 };
            e.ctrlLater = { trust: rc ? rc.trust : sim.cfg.trust0, friend: rc ? rc.friend : 0 };
          }
        }
        if (sim.tick > e.t + WIN) pending.splice(i, 1);
      }
    }
  }
  const ok = ev.filter(e => e.later);
  const dG = ok.map(e => e.later.trust - e.before.trust), dC = ok.map(e => e.ctrlLater.trust - e.ctrlBefore.trust);
  const fG = ok.map(e => e.later.friend - e.before.friend), fC = ok.map(e => e.ctrlLater.friend - e.ctrlBefore.friend);
  const rate = (k, w) => r3(mean(ev.map(e => e[k][w] > 0 ? 1 : 0)));
  save('C', {
    shareEvents: ev.length, withFollowUp: ok.length, lagTicks: LAG, behaviourWindow: WIN,
    immediateTrustGain: r3(mean(ev.map(e => e.after0.trust - e.before.trust))), immediateFriendGain: r3(mean(ev.map(e => e.after0.friend - e.before.friend))),
    trustDelta: { giver: r3(mean(dG)), control: r3(mean(dC)), mw: mannWhitney(dG, dC) },
    friendDelta: { giver: r3(mean(fG)), control: r3(mean(fC)), mw: mannWhitney(fG, fC) },
    trustLevelAfterLag: { giver: r3(mean(ok.map(e => e.later.trust))), control: r3(mean(ok.map(e => e.ctrlLater.trust))) },
    behaviourWithin1500: {
      followRate: { giver: rate('follow', 'g'), control: rate('follow', 'c') },
      shareBackRate: { giver: rate('shareBack', 'g'), control: rate('shareBack', 'c') },
      competeRate: { giver: rate('compete', 'g'), control: rate('compete', 'c') },
      socializeRate: { giver: rate('social', 'g'), control: rate('social', 'c') },
    },
    sample: ev.slice(0, 5),
  });
}

// ================= TEST D: scarcity → migration & competition =================
function testD() {
  const T0 = 8000, DUR = 3000, rows = [];
  for (const seed of SEEDS) {
    const res = {};
    for (const mode of ['control', 'drought']) {
      const sim = E.createSim(seed);
      for (let t = 0; t < T0; t++) sim.step();
      if (mode === 'drought') sim.addDrought(0, 0, 32, 64, 0.03, DUR, 0.2);
      const startWest = new Set(sim.agents.filter(a => a.x < 32).map(a => a.id));
      const westFrac0 = startWest.size / sim.agents.length;
      const groupAt = new Map(sim.agents.map(a => [a.id, a.group]));
      const g0 = new Map(sim.groups.map(g => [g.id, { cx: g.cx, cy: g.cy }]));
      const f0 = sim.stats.fights, d0 = sim.stats.deaths, ft0 = sim.stats.actTicks[E.FOLLOW], tot0 = sim.stats.actTicks.reduce((a, b) => a + b, 0);
      const fightPos = []; sim.hook = (type, d) => { if (type === 'contest') fightPos.push(d.x); };
      let popTicks = 0, groupMove = [];
      for (let t = 0; t < DUR; t++) { sim.step(); popTicks += sim.agents.length; }
      for (const g of sim.groups) { const o = g0.get(g.id); if (o) groupMove.push(Math.hypot(g.cx - o.cx, g.cy - o.cy)); }
      const alive = sim.agents.filter(a => startWest.has(a.id));
      const migrated = alive.filter(a => a.x >= 32);
      // collective migration: migrant ended within 8 tiles of ≥1 migrant from its own starting group
      let together = 0;
      for (const a of migrated) { const g = groupAt.get(a.id); if (g <= 0) continue; if (migrated.some(b => b !== a && groupAt.get(b.id) === g && Math.hypot(a.x - b.x, a.y - b.y) < 8)) together++; }
      const tot = sim.stats.actTicks.reduce((a, b) => a + b, 0) - tot0;
      res[mode] = {
        westFracStart: r3(westFrac0), westFracEnd: r3(sim.agents.filter(a => a.x < 32).length / Math.max(1, sim.agents.length)),
        westSurvivors: alive.length, migratedEast: migrated.length, migratedRate: r3(migrated.length / Math.max(1, alive.length)), migratedWithGroupmates: together,
        fights: sim.stats.fights - f0, fightsPer1000AgentTicks: r3((sim.stats.fights - f0) / popTicks * 1000), fightsEast: fightPos.filter(x => x >= 32).length,
        deaths: sim.stats.deaths - d0, followShare: r3((sim.stats.actTicks[E.FOLLOW] - ft0) / tot), meanGroupCentroidMove: r3(mean(groupMove)), groupsTracked: groupMove.length,
      };
    }
    rows.push({ seed, ...res });
  }
  const agg = (mode, k) => r3(mean(rows.map(r => r[mode][k])));
  const keys = Object.keys(rows[0].control);
  save('D', { start: T0, duration: DUR, region: 'west half (x<32), regrowth×0.03, standing food×0.2',
    mean: Object.fromEntries(keys.map(k => [k, { control: agg('control', k), drought: agg('drought', k) }])),
    seedsWithMoreFights: rows.filter(r => r.drought.fightsPer1000AgentTicks > r.control.fightsPer1000AgentTicks).length,
    seedsWithMoreMigration: rows.filter(r => r.drought.migratedRate > r.control.migratedRate).length,
    perSeed: rows });
}

// ================= TEST E: reproducibility =================
function testE() {
  const T = 20000, CK = [1000, 5000, 10000, 15000, 20000];
  const hashes = (seed) => { const sim = E.createSim(seed); const h = {}; for (let t = 1; t <= T; t++) { sim.step(); if (CK.includes(t)) h[t] = sim.stateHash(); } return { h, summary: sim.summary() }; };
  const r1 = hashes(MAIN_SEED), r2 = hashes(MAIN_SEED), r3_ = hashes(MAIN_SEED + 1);
  // save/restore mid-run, through JSON text, into a fresh VM context
  const sim = E.createSim(MAIN_SEED); for (let t = 1; t <= 7000; t++) sim.step();
  const text = JSON.stringify(sim.serialize());
  const E2 = loadEngine(); const sim2 = E2.deserialize(JSON.parse(text));
  const hr = {}; for (let t = 7001; t <= T; t++) { sim2.step(); if (CK.includes(t)) hr[t] = sim2.stateHash(); }
  const sameRun = CK.every(t => r1.h[t] === r2.h[t]);
  const restoreSame = CK.filter(t => t > 7000).every(t => hr[t] === r1.h[t]);
  const diffSeed = CK.every(t => r1.h[t] !== r3_.h[t]);
  save('E', { checkpoints: CK, run1: r1.h, run2: r2.h, otherSeed: r3_.h, restoredFrom7000: hr, sameSeedIdentical: sameRun, saveRestoreIdentical: restoreSame, differentSeedDiffers: diffSeed,
    saveSizeKB: r3(text.length / 1024), summaryRun1: r1.summary, summaryRun2: r2.summary });
}

// ================= TEST F: personality modification =================
function testF() {
  const T = 15000, out = {};
  const metrics = {
    A: (a) => ({ initiatedPer1k: a.st.initiated / a.life * 1000, contestsPer1k: (a.st.won + a.st.lost) / a.life * 1000, compete: actFrac(a.st)[E.COMPETE] }),
    C: (a) => ({ cellsExplored: E.visitedCount(a), distPer1k: a.st.dist / a.life * 1000, explore: actFrac(a.st)[E.EXPLORE] }),
    F: (a) => ({ escape: actFrac(a.st)[E.ESCAPE], compete: actFrac(a.st)[E.COMPETE], initiatedPer1k: a.st.initiated / a.life * 1000 }),
    S: (a) => ({ follow: actFrac(a.st)[E.FOLLOW], socialize: actFrac(a.st)[E.SOCIAL], sharesGivenPer1k: a.st.gave / a.life * 1000, inGroup: a.gs / Math.max(1, a.gn) }),
  };
  for (const tr of ['A', 'C', 'F', 'S']) {
    const hi = {}, lo = {}, seedWins = {};
    for (const seed of SEEDS) {
      const sim = E.createSim(seed);
      const hiIds = new Set(), loIds = new Set();
      sim.agents.forEach((a, i) => { if (i % 2 === 0) { a[tr] = 0.9; hiIds.add(a.id); } else { a[tr] = 0.1; loIds.add(a.id); } });
      const snap = new Map(); // last seen copy of stats (agents may die)
      for (let t = 0; t < T; t++) {
        sim.step();
        if (t % 50 === 0) for (const a of sim.agents) if (hiIds.has(a.id) || loIds.has(a.id)) {
          const s = snap.get(a.id) || { gs: 0, gn: 0 }; s.gs += a.group > 0 ? 1 : 0; s.gn++;
          s.st = JSON.parse(JSON.stringify(a.st)); s.visited = Uint8Array.from(a.visited); s.life = sim.tick - Math.max(0, a.born); snap.set(a.id, s);
        }
      }
      const seedVals = { hi: {}, lo: {} };
      for (const [id, s] of snap) {
        if (s.life < 1500) continue;
        const m = metrics[tr]({ st: s.st, visited: s.visited, life: s.life, gs: s.gs, gn: s.gn });
        const tgt = hiIds.has(id) ? hi : lo, sv = hiIds.has(id) ? seedVals.hi : seedVals.lo;
        for (const k in m) { (tgt[k] = tgt[k] || []).push(m[k]); (sv[k] = sv[k] || []).push(m[k]); }
      }
      for (const k in seedVals.hi) { seedWins[k] = (seedWins[k] || 0) + (mean(seedVals.hi[k]) > mean(seedVals.lo[k]) ? 1 : 0); }
    }
    out[tr] = {};
    for (const k in hi) out[tr][k] = { high: r3(mean(hi[k])), low: r3(mean(lo[k])), nHigh: hi[k].length, nLow: lo[k].length, mw_p: mannWhitney(hi[k], lo[k]).p, seedsHighGreater: `${seedWins[k]}/${SEEDS.length}` };
  }
  save('F', { design: 'within-run split: even-index initial agents trait=0.9, odd-index=0.1; other traits unchanged; 5 seeds × 15000 ticks', results: out });
}

// ================= P: performance & memory =================
function testP() {
  if (typeof global.gc !== 'function') console.warn('run with --expose-gc for heap numbers');
  const sim = E.createSim(MAIN_SEED); const T = 100000; const samples = [];
  let maxMem = 0, maxRel = 0, maxSig = 0;
  let t0 = performance.now(), ticks = 0;
  for (let t = 1; t <= T; t++) {
    sim.step(); ticks++;
    if (t % 50 === 0) for (const a of sim.agents) { if (a.memory.length > maxMem) maxMem = a.memory.length; if (a.rel.size > maxRel) maxRel = a.rel.size; }
    maxSig = Math.max(maxSig, sim.signals.length);
    if (t % 10000 === 0) {
      if (global.gc) global.gc();
      const ms = (performance.now() - t0) / ticks; t0 = performance.now(); ticks = 0;
      samples.push({ t, pop: sim.agents.length, msPerTick: r3(ms), heapMB: r3(process.memoryUsage().heapUsed / 1048576), series: sim.stats.series.length, log: sim.log.length, fx: sim.fx.length, groups: sim.groups.length, saveKB: r3(JSON.stringify(sim.serialize()).length / 1024) });
    }
  }
  // scaling: ms/tick at forced population sizes
  const scaling = [];
  for (const n of [40, 80, 160]) {
    const s = E.createSim(7, { nAgents: n, popCap: n }); for (let t = 0; t < 500; t++) s.step();
    const a = performance.now(); for (let t = 0; t < 2000; t++) s.step(); scaling.push({ agents: n, popAfter: s.agents.length, msPerTick: r3((performance.now() - a) / 2000) });
  }
  save('P', { ticks: T, memCap: sim.cfg.memCap, relCap: sim.cfg.relCap, maxMemoryEntriesSeen: maxMem, maxRelationsSeen: maxRel, maxSignals: maxSig, samples, scaling });
}

const which = process.argv[2] || 'all';
const tests = { A: testA, B: testB, C: testC, D: testD, E: testE, F: testF, P: testP };
for (const k of (which === 'all' ? Object.keys(tests) : which.split(','))) { const t = Date.now(); tests[k](); console.log(`[${k}] ${((Date.now() - t) / 1000).toFixed(1)}s`); }
