// Stage 2a verification: communal storehouse, free-riding, punishment. → tests/results/store.json
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
import { loadEngine } from './emergence-tests-lib.mjs';
const E = loadEngine(); const OUT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'results');
const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8], T = 40000, which = process.argv[2] || 'all';
const mean = (a) => a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN;
const r3 = (v) => Math.round(v * 1000) / 1000;
function rank(a) { const idx = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]); const r = new Array(a.length); let i = 0; while (i < idx.length) { let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++; for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1; i = j + 1; } return r; }
function pearson(x, y) { const mx = mean(x), my = mean(y); let n = 0, dx = 0, dy = 0; for (let i = 0; i < x.length; i++) { n += (x[i] - mx) * (y[i] - my); dx += (x[i] - mx) ** 2; dy += (y[i] - my) ** 2; } return n / Math.sqrt(dx * dy); }
const spearman = (x, y) => pearson(rank(x), rank(y));
function permP(x, y, nPerm = 2000) { const r0 = Math.abs(spearman(x, y)); const rng = new E.RNG(777); const yy = rank(y).slice(), rx = rank(x); let c = 0; for (let p = 0; p < nPerm; p++) { for (let i = yy.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [yy[i], yy[j]] = [yy[j], yy[i]]; } if (Math.abs(pearson(rx, yy)) >= r0) c++; } return (c + 1) / (nPerm + 1); }
function normCdf(z) { const t = 1 / (1 + 0.2316419 * z), d = 0.3989423 * Math.exp(-z * z / 2); return 1 - d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); }
function mw(a, b) { const all = a.map(v => [v, 0]).concat(b.map(v => [v, 1])); const r = rank(all.map(v => v[0])); let ra = 0; for (let i = 0; i < a.length; i++) ra += r[i]; const U = ra - a.length * (a.length + 1) / 2, mu = a.length * b.length / 2, s = Math.sqrt(a.length * b.length * (a.length + b.length + 1) / 12); return { p: r3(2 * (1 - normCdf(Math.abs((U - mu) / s)))) }; }

// one run → per-agent ledgers (alive at end + recorded at death) and run-level metrics
function run(seed, cfg, ticks = T) {
  const sim = E.createSim(seed, cfg), led = [], acc = [], pun = [];
  let minPop = 1e9, popSum = 0, n = 0, wStarve = 0, popTicks = 0;
  sim.hook = (type, d, s) => {
    if (type === 'death') { if (d.cause === 'starvation' && s.season() === 3) wStarve++; }
    else if (type === 'accuse') acc.push(d); else if (type === 'punish') pun.push(d);
  };
  // capture ledger/traits at death via the agent object (hook gets only id) → snapshot each 100 ticks
  const snap = new Map();
  for (let t = 0; t < ticks; t++) {
    sim.step(); popTicks += sim.agents.length;
    if (sim.agents.length < minPop) minPop = sim.agents.length;
    if (t % 200 === 0) { popSum += sim.agents.length; n++; }
    if (t % 100 === 0) for (const a of sim.agents) snap.set(a.id, { id: a.id, S: a.S, A: a.A, F: a.F, C: a.C, contrib: a.contrib, taken: a.taken, born: a.born, last: sim.tick });
  }
  for (const a of sim.agents) snap.set(a.id, { id: a.id, S: a.S, A: a.A, F: a.F, C: a.C, contrib: a.contrib, taken: a.taken, born: a.born, last: sim.tick });
  const S = sim.stats;
  return { sim, snap: [...snap.values()], acc, pun, m: { minPop, meanPop: popSum / n, starve: S.deathsBy.starvation, winterStarve: wStarve, dep: S.depositAmt, wd: S.withdrawAmt, depPerAgentKTick: S.depositAmt / popTicks * 1000, accusations: S.accusations, punishments: S.punishments, fights: S.fights, deaths: S.deaths, final: sim.agents.length } };
}
const avg = (rows, k) => r3(mean(rows.map(r => r.m[k])));
const out = {};

if (which === 'all' || which === 'S1') {
  const on = SEEDS.map(s => run(s, {})), off = SEEDS.map(s => run(s, { storeOn: false }));
  const keys = ['minPop', 'meanPop', 'starve', 'winterStarve'];
  out.S1_storeVsNone = { design: `8 seeds × ${T} ticks (≈6.7 years), harsh winter (regrowth ×0.05)`, store: Object.fromEntries(keys.map(k => [k, avg(on, k)])), noStore: Object.fromEntries(keys.map(k => [k, avg(off, k)])),
    mw_p: Object.fromEntries(keys.map(k => [k, mw(on.map(r => r.m[k]), off.map(r => r.m[k])).p])),
    seedsStoreBetterMinPop: on.filter((r, i) => r.m.minPop > off[i].m.minPop).length, seedsLessWinterStarve: on.filter((r, i) => r.m.winterStarve < off[i].m.winterStarve).length,
    foodDepositedPerRun: avg(on, 'dep'), foodWithdrawnPerRun: avg(on, 'wd') };
}
if (which === 'all' || which === 'S2') {
  const P = SEEDS.map(s => run(s, { punish: true })), N = SEEDS.map(s => run(s, { punish: false }));
  const freeShare = (rows) => { const all = rows.flatMap(r => r.snap).filter(a => a.taken > 0.3); return r3(all.filter(a => a.contrib < 0.5 * a.taken).length / Math.max(1, all.length)); };
  const accAll = P.flatMap(r => r.acc), punAll = P.flatMap(r => r.pun);
  out.S2_punishment = { punishOn: { depositPerAgentKTick: avg(P, 'depPerAgentKTick'), freeRiderShareAmongTakers: freeShare(P), minPop: avg(P, 'minPop'), winterStarve: avg(P, 'winterStarve'), fights: avg(P, 'fights'), punishments: avg(P, 'punishments'), accusations: avg(P, 'accusations') },
    punishOff: { depositPerAgentKTick: avg(N, 'depPerAgentKTick'), freeRiderShareAmongTakers: freeShare(N), minPop: avg(N, 'minPop'), winterStarve: avg(N, 'winterStarve'), fights: avg(N, 'fights'), punishments: avg(N, 'punishments'), accusations: avg(N, 'accusations') },
    mw_p: { deposit: mw(P.map(r => r.m.depPerAgentKTick), N.map(r => r.m.depPerAgentKTick)).p, minPop: mw(P.map(r => r.m.minPop), N.map(r => r.m.minPop)).p, winterStarve: mw(P.map(r => r.m.winterStarve), N.map(r => r.m.winterStarve)).p },
    seedsMoreDepositWithPunish: P.filter((r, i) => r.m.depPerAgentKTick > N[i].m.depPerAgentKTick).length,
    accusationAccuracy: { events: accAll.length, accusedHadContributed_0_3plus: r3(accAll.filter(a => a.aContrib >= 0.3).length / Math.max(1, accAll.length)), accusedWithZeroContribution: r3(accAll.filter(a => a.aContrib < 0.05).length / Math.max(1, accAll.length)) },
    punishmentTargets: { events: punAll.length, targetHadContributed_0_3plus: r3(punAll.filter(a => a.bContrib >= 0.3).length / Math.max(1, punAll.length)), targetContribLessThanHalfOfTaken: r3(punAll.filter(a => a.bContrib < 0.5 * Math.max(a.bTaken, 0.3)).length / Math.max(1, punAll.length)) } };
}
if (which === 'all' || which === 'S3') {
  const R = SEEDS.map(s => run(s, {})); const ag = R.flatMap(r => r.snap).filter(a => a.last - Math.max(0, a.born) >= 3000);
  const life = (a) => (a.last - Math.max(0, a.born)) / 1000;
  const cr = ag.map(a => a.contrib / life(a)), tr = ag.map(a => a.taken / life(a)), net = ag.map(a => (a.taken - a.contrib) / life(a));
  const q = (key) => { const idx = ag.map((a, i) => i).sort((x, y) => ag[x][key] - ag[y][key]); return [0, 1, 2, 3].map(k => { const part = idx.slice(Math.floor(k * idx.length / 4), Math.floor((k + 1) * idx.length / 4)); return { range: `${r3(ag[part[0]][key])}-${r3(ag[part[part.length - 1]][key])}`, n: part.length, contribPerKTick: r3(mean(part.map(i => cr[i]))), takenPerKTick: r3(mean(part.map(i => tr[i]))), net: r3(mean(part.map(i => net[i]))) }; }); };
  out.S3_personality = { n: ag.length, S_vs_contribution: { rho: r3(spearman(ag.map(a => a.S), cr)), p: permP(ag.map(a => a.S), cr) }, A_vs_contribution: { rho: r3(spearman(ag.map(a => a.A), cr)), p: permP(ag.map(a => a.A), cr) },
    S_vs_netTaking: { rho: r3(spearman(ag.map(a => a.S), net)), p: permP(ag.map(a => a.S), net) }, A_vs_netTaking: { rho: r3(spearman(ag.map(a => a.A), net)), p: permP(ag.map(a => a.A), net) }, byS_quartile: q('S'), byA_quartile: q('A') };
}
if (which === 'all' || which === 'S4') {
  const CK = [1000, 8000, 20000, 30000]; const H = (cfg) => { const sim = E.createSim(20261212, cfg), h = {}; for (let t = 1; t <= 30000; t++) { sim.step(); if (CK.includes(t)) h[t] = sim.stateHash(); } return h; };
  const a = H({}), b = H({}); const sim = E.createSim(20261212); for (let t = 1; t <= 12000; t++) sim.step();
  const text = JSON.stringify(sim.serialize()); const E2 = loadEngine(); const s2 = E2.deserialize(JSON.parse(text)); const hr = {}; for (let t = 12001; t <= 30000; t++) { s2.step(); if (CK.includes(t)) hr[t] = s2.stateHash(); }
  // regression: store off + v1.0 winter reproduces the v1.0 trajectory (hash recorded in results/E.json)
  const v10 = JSON.parse(fs.readFileSync(path.join(OUT, 'E.json'), 'utf8')).run1['20000'];
  const sim3 = E.createSim(20261212, { storeOn: false, seasonMul: [1.0, 1.3, 0.6, 0.25] }); for (let t = 1; t <= 20000; t++) sim3.step();
  out.S4_determinism = { sameSeedIdentical: CK.every(t => a[t] === b[t]), saveRestoreIdentical: [20000, 30000].every(t => hr[t] === a[t]), hashes: a, v10RegressionStoreOff: { v10Hash: v10, nowHash: sim3.stateHash(), identical: v10 === sim3.stateHash() } };
}
const f = path.join(OUT, which === 'all' ? 'store.json' : 'store_' + which + '.json'); let prev = {};
fs.writeFileSync(f, JSON.stringify({ ...prev, ...out }, null, 1)); console.log(JSON.stringify(out, null, 1));
