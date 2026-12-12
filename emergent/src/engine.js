/* EMERGENT engine — DOM-free. Embedded verbatim into index.html by build.mjs. */
(function (root) {
'use strict';

const W = 64, H = 64, NT = W * H;
const GRASS = 0, FOREST = 1, WATER = 2, BARREN = 3;
const TILE_NAMES = ['Grass', 'Forest', 'Water', 'Barren'];

const EXPLORE = 0, SEARCH = 1, EAT = 2, FOLLOW = 3, SOCIAL = 4, SHARE = 5, ESCAPE = 6, COMPETE = 7, REST = 8, REPRO = 9, CONTRIB = 10, WITHDRAW = 11, NACT = 12;
const ACT_NAMES = ['Explore', 'SearchFood', 'Eat', 'Follow', 'Socialize', 'ShareFood', 'Escape', 'Compete', 'Rest', 'Reproduce', 'Contribute', 'Withdraw'];

// memory types
const M_GAVE = 0, M_RECEIVED = 1, M_ATTACKED_BY = 2, M_ATTACKED = 3, M_CONTEST_LOST = 4, M_CONTEST_WON = 5,
  M_COOP = 6, M_FOLLOWED = 7, M_LED = 8, M_DANGER = 9, M_FOOD = 10, M_KIN = 11, M_FREERIDE = 12, M_CONTRIB = 13;
const MEM_NAMES = ['GaveFood', 'ReceivedFood', 'AttackedBy', 'Attacked', 'LostContest', 'DefendedContest',
  'Cooperated', 'Followed', 'WasFollowed', 'Danger', 'FoodSpot', 'Kin', 'FreeRider', 'SawContribute'];
const MEM_TAU = [3000, 3500, 4000, 3000, 2500, 2500, 2000, 1500, 1500, 2000, 1500, 8000, 4000, 3000];
const MEM_POS = [1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1]; // contributes to positive social memory
const MEM_NEG = [0, 0, 1, 0, 0.5, 0, 0, 0, 0, 0.6, 0, 0, 0.8, 0];

const SIG_FOOD = 0, SIG_ALARM = 1, SIG_CALL = 2;
const SIG_NAMES = ['FOOD', 'ALARM', 'CALL'];

const DEFAULT_CFG = {
  nAgents: 40,
  senseR: 7, foodR: 5, hearR: 14, compR: 4, sigTTL: 40,
  decideEvery: 5,
  speed: 0.1,
  hungerRate: 0.0009, moveHunger: 1.35, moveCost: 0.0007, runCost: 0.002, restGain: 0.0045, idleGain: 0.0004,
  eatRate: 0.025, eatMin: 0.08, carryCap: 0.6,
  starveDmg: 0.0012, exhaustDmg: 0.0005, regen: 0.0006,
  adultAge: 900, maxAgeMin: 14000, maxAgeVar: 8000,
  reproCD: 2000, reproDensity: 6, reproFood: 3.0, popCap: 160,
  mutation: 0.06,
  memCap: 24, relCap: 24, trust0: 0.15,
  nPatches: 24, regrow: 0.0035, grassCap: 0.1, forestCap: 0.18, barrenCap: 0.01,
  seasonLen: 1500, seasonMul: [1.0, 1.3, 0.6, 0.05], patchMove: 0.2,
  groupEvery: 50, groupBond: 0.3, groupDist: 10, groupMin: 3,
  noise: 0.1, commit: 0.1,
  // --- communal storehouse (stage 2a) ---
  storeOn: true, storeCap: 30, storeDecay: 0.00002, storeTake: 0.5, storeSeason: [0.5, 0.8, 1.0, 0.1],
  punish: true, // contributors may confront suspected free-riders
  ablateRel: false, // experiment switch: decisions ignore relationships & social memory
  seriesEvery: 100, seriesCap: 1000, logCap: 300,
};
const SEASON_NAMES = ['Spring', 'Summer', 'Autumn', 'Winter'];

// ---------------- RNG (mulberry32) ----------------
function hashSeed(n) {
  let h = (n >>> 0) ^ 0x9E3779B9;
  h = Math.imul(h ^ (h >>> 16), 0x85EBCA6B);
  h = Math.imul(h ^ (h >>> 13), 0xC2B2AE35);
  h ^= h >>> 16;
  return (h >>> 0) || 1;
}
class RNG {
  constructor(seed) { this.s = seed | 0; }
  next() {
    let t = (this.s = (this.s + 0x6D2B79F5) | 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  gauss() {
    const u = Math.max(1e-12, this.next()), v = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.283185307179586 * v);
  }
}

const SUR = ['김','이','박','최','정','강','조','윤','장','임','한','오','서','신','권','황','안','송','류','홍','전','고','문','양'];
const GIV = ['민호','서연','지우','하준','수진','도윤','예린','시우','나연','준서','하은','건우','소율','태민','유나','재현','다온','현우','채원','은우','지안','동하','세아','주원','리아','승민','아린','도현','연우','성훈','보람','태양','가온','누리','다솜'];
function nameOf(id) { const i = id - 1, k = Math.floor(i / 840); return SUR[i % 24] + GIV[i % 35] + (k ? ' ' + (k + 1) + '세' : ''); }
function epithet(a) {
  const d = [[a.C, '호기심 많은', '느긋한'], [a.F, '겁 많은', '대담한'], [a.A, '다혈질', '온순한'], [a.S, '사교적인', '외톨이']]
    .map(([v, hi, lo]) => ({ m: Math.abs(v - 0.5), t: v >= 0.5 ? hi : lo })).filter(x => x.m >= 0.15).sort((x, y) => y.m - x.m).slice(0, 2);
  return d.length ? d.map(x => x.t).join(' · ') : '평범한';
}
function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

// ---------------- World ----------------
function genTerrain(seed) {
  const r = new RNG(hashSeed(seed ^ 0x5EED));
  function lattice(n) { const g = new Float64Array((n + 1) * (n + 1)); for (let i = 0; i < g.length; i++) g[i] = r.next(); return g; }
  function sample(g, n, x, y) {
    const fx = x * n, fy = y * n;
    const ix = Math.min(n - 1, fx | 0), iy = Math.min(n - 1, fy | 0);
    let tx = fx - ix, ty = fy - iy;
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty);
    const s = n + 1;
    const a = g[iy * s + ix], b = g[iy * s + ix + 1], c = g[(iy + 1) * s + ix], d = g[(iy + 1) * s + ix + 1];
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
  }
  const e1 = lattice(4), e2 = lattice(8), e3 = lattice(16), m1 = lattice(4), m2 = lattice(8);
  const type = new Uint8Array(NT);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = (x + 0.5) / W, v = (y + 0.5) / H;
    const elev = 0.6 * sample(e1, 4, u, v) + 0.3 * sample(e2, 8, u, v) + 0.1 * sample(e3, 16, u, v);
    const moist = 0.65 * sample(m1, 4, u, v) + 0.35 * sample(m2, 8, u, v);
    let t;
    if (elev < 0.33) t = WATER;
    else if (moist > 0.58) t = FOREST;
    else if (moist < 0.32) t = BARREN;
    else t = GRASS;
    type[y * W + x] = t;
  }
  // fertility: near water bonus
  const fert = new Float32Array(NT);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (type[i] === WATER) { fert[i] = 0; continue; }
    let nearW = false;
    for (let dy = -2; dy <= 2 && !nearW; dy++) for (let dx = -2; dx <= 2; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < W && yy < H && type[yy * W + xx] === WATER) { nearW = true; break; }
    }
    fert[i] = nearW ? 1.4 : 1.0;
  }
  return { type, fert };
}

// ---------------- Sim ----------------
function Sim(seed, cfgOverrides) {
  this.seed = seed >>> 0;
  this.cfgOverrides = cfgOverrides ? JSON.parse(JSON.stringify(cfgOverrides)) : {};
  this.cfg = Object.assign({}, DEFAULT_CFG, this.cfgOverrides);
  const terr = genTerrain(this.seed);
  this.type = terr.type; this.fert = terr.fert;
  { // storehouse sits on the land tile closest to the map centre (deterministic)
    let bd = 1e9, bx = 32, by = 32;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (this.type[y * W + x] !== WATER) { const d = (x - 31.5) ** 2 + (y - 31.5) ** 2; if (d < bd) { bd = d; bx = x; by = y; } }
    this.storeX = bx + 0.5; this.storeY = by + 0.5; this.store = 0;
  }
  this.food = new Float32Array(NT);
  this.cap = new Float32Array(NT);
  this.occ = new Uint8Array(NT);
  this.rng = new RNG(hashSeed(this.seed));
  this.tick = 0;
  this.nextId = 1;
  this.agents = [];
  this.idMap = new Map();
  this.patches = [];
  this.droughts = [];
  this.signals = [];
  this.groups = [];
  this.nextGroupId = 1;
  this.log = [];
  this.story = []; this.storyN = 0;
  this.fx = []; // transient visual effects (not saved, not part of state)
  this.hook = null;
  this.traceDecisions = false;
  this.pendingBirths = [];
  this.stats = {
    births: 0, deaths: 0, deathsBy: { starvation: 0, age: 0, fight: 0, exhaustion: 0 },
    shares: 0, shareAmount: 0, fights: 0, signals: [0, 0, 0], heard: 0,
    groupFormed: 0, groupDissolved: 0, groupSplit: 0, groupMerged: 0, leaves: 0, joins: 0,
    followEpisodes: 0, coops: 0, actTicks: new Array(NACT).fill(0), series: [],
    totalEver: 0, maxGen: 0, bonds: 0, sigRels: 0,
    deposits: 0, depositAmt: 0, withdraws: 0, withdrawAmt: 0, accusations: 0, punishments: 0, spoiled: 0, storeEmpty: 0,
  };
  this.grid = []; for (let i = 0; i < 256; i++) this.grid.push([]);
}

Sim.prototype.init = function () {
  const cfg = this.cfg, rng = this.rng;
  // patches
  for (let k = 0; k < cfg.nPatches; k++) this.patches.push(this.newPatch());
  this.recomputeCap();
  for (let i = 0; i < NT; i++) this.food[i] = this.cap[i] * 0.7;
  for (let k = 0; k < cfg.nAgents; k++) {
    const p = this.randomLand();
    const a = this.makeAgent(p.x + rng.next() * 0.8 + 0.1, p.y + rng.next() * 0.8 + 0.1, {
      C: 0.05 + 0.9 * rng.next(), F: 0.05 + 0.9 * rng.next(), A: 0.05 + 0.9 * rng.next(), S: 0.05 + 0.9 * rng.next(),
    }, 0, [0, 0]);
    a.hunger = 0.2 + 0.3 * rng.next();
    a.energy = 0.6 + 0.3 * rng.next();
    a.born = -Math.floor(rng.next() * 4000) - cfg.adultAge;
    this.addAgent(a);
  }
  this.pushLog('world', `세계 생성 (seed ${this.seed}), 개체 ${cfg.nAgents}마리`);
  return this;
};

Sim.prototype.randomLand = function () {
  for (let tries = 0; tries < 1000; tries++) {
    const x = (this.rng.next() * W) | 0, y = (this.rng.next() * H) | 0;
    if (this.type[y * W + x] !== WATER) return { x, y };
  }
  return { x: 32, y: 32 };
};

Sim.prototype.newPatch = function () {
  const rng = this.rng;
  let p = null;
  for (let tries = 0; tries < 50; tries++) {
    const c = this.randomLand();
    const i = c.y * W + c.x;
    const acc = this.type[i] === BARREN ? 0.15 : (this.fert[i] > 1 ? 1 : 0.6);
    p = { x: c.x, y: c.y, r: 1.2 + rng.next() * 1.4, peak: 1.0 + rng.next() * 1.0 };
    if (rng.next() < acc) break;
  }
  return p;
};

Sim.prototype.recomputeCap = function () {
  const cfg = this.cfg, cap = this.cap, type = this.type, fert = this.fert;
  for (let i = 0; i < NT; i++) {
    const t = type[i];
    cap[i] = t === WATER ? 0 : (t === FOREST ? cfg.forestCap : t === GRASS ? cfg.grassCap : cfg.barrenCap) * fert[i];
  }
  for (const p of this.patches) {
    const R = Math.ceil(p.r);
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      const x = p.x + dx, y = p.y + dy;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      const i = y * W + x;
      if (type[i] === WATER) continue;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d > p.r) continue;
      cap[i] += p.peak * (1 - d / (p.r + 0.5)) * (type[i] === BARREN ? 0.5 : 1);
    }
  }
  for (let i = 0; i < NT; i++) if (this.food[i] > cap[i]) this.food[i] = cap[i];
};

Sim.prototype.season = function () { return Math.floor(this.tick / this.cfg.seasonLen) % 4; };
Sim.prototype.day = function () { return this.tick / 600; };

Sim.prototype.makeAgent = function (x, y, tr, gen, parents) {
  const cfg = this.cfg, rng = this.rng;
  const ang = rng.next() * Math.PI * 2;
  return {
    id: this.nextId++, gen, p1: parents[0], p2: parents[1],
    x, y, px: x, py: y, hx: Math.cos(ang), hy: Math.sin(ang), side: rng.next() < 0.5 ? 1 : -1,
    hunger: 0.3, energy: 0.8, health: 1, carry: 0,
    C: clamp01(tr.C), F: clamp01(tr.F), A: clamp01(tr.A), S: clamp01(tr.S),
    alarm: 0, born: this.tick, maxAge: cfg.maxAgeMin + Math.floor(rng.next() * cfg.maxAgeVar),
    action: REST, target: -1, tx: x, ty: y, exploreT: 0,
    threatId: -1, dangerX: x, dangerY: y,
    nextDecide: this.tick + (this.nextId % cfg.decideEvery),
    lastSocial: this.tick, lastFoodT: this.tick, reproCD: this.tick + cfg.reproCD * 0.5, competeCD: 0,
    followT: 0, socialT: 0, lastHitT: -9999, lastSigT: -9999, lastCallT: -9999, lastHitBy: -1,
    moved: 0, followers: 0, group: -1, kids: 0, contrib: 0, taken: 0, hero: false, punishFor: -1,
    memory: [], rel: new Map(),
    st: { act: new Array(NACT).fill(0), gave: 0, got: 0, won: 0, lost: 0, initiated: 0, dist: 0, decisions: 0, deposits: 0, withdraws: 0 },
    visited: new Uint8Array(32),
    scores: new Float32Array(NACT),
    alive: true,
  };
};

Sim.prototype.addAgent = function (a) {
  this.agents.push(a); this.idMap.set(a.id, a);
  this.stats.totalEver++;
  if (a.gen > this.stats.maxGen) this.stats.maxGen = a.gen;
  this.markVisited(a);
};

Sim.prototype.markVisited = function (a) {
  const c = ((a.y >> 2) << 4) | (a.x >> 2);
  a.visited[c >> 3] |= 1 << (c & 7);
};
function visitedCount(a) { let n = 0; for (let i = 0; i < 32; i++) { let v = a.visited[i]; while (v) { n += v & 1; v >>= 1; } } return n; }
function isVisited(a, x, y) { const c = (((y | 0) >> 2) << 4) | ((x | 0) >> 2); return (a.visited[c >> 3] >> (c & 7)) & 1; }

Sim.prototype.isJuv = function (a) { return this.tick - a.born < this.cfg.adultAge; };

Sim.prototype.pushLog = function (type, text) {
  this.log.push({ t: this.tick, type, text });
  if (this.log.length > this.cfg.logCap) this.log.splice(0, this.log.length - this.cfg.logCap);
};
// Highlights: only emitted from conditions actually checked against state/memory at the moment of the event.
Sim.prototype.highlight = function (kind, text, ids, x, y, score, key) {
  const st = this.story;
  if (key) for (let i = st.length - 1; i >= 0 && i >= st.length - 40; i--) if (st[i].key === key && this.tick - st[i].t < 3000) return;
  st.push({ n: ++this.storyN, t: this.tick, kind, text, ids, x, y, score, key: key || '' });
  if (st.length > 80) st.splice(0, st.length - 80);
  this.pushLog('hl', text);
  this.emit('highlight', st[st.length - 1]);
};
Sim.prototype.pushFx = function (type, x, y, x2, y2) {
  this.fx.push({ type, x, y, x2, y2, t: this.tick });
  if (this.fx.length > 80) this.fx.splice(0, this.fx.length - 80);
};
Sim.prototype.emit = function (type, data) { if (this.hook) this.hook(type, data, this); };

// ---------------- Memory ----------------
function memEff(m, now) { return m.s * Math.exp(-(now - m.t) / MEM_TAU[m.type]); }
Sim.prototype.remember = function (a, type, other, x, y, s) {
  const now = this.tick, mem = a.memory;
  for (let i = 0; i < mem.length; i++) {
    const m = mem[i];
    if (m.type !== type || m.other !== other) continue;
    if (other <= 0 && Math.abs(m.x - x) + Math.abs(m.y - y) > 4) continue;
    m.s = Math.min(2, memEff(m, now) + s * 0.6); m.t = now; m.x = x; m.y = y; m.n++;
    return;
  }
  const m = { type, other, x, y, t: now, s, n: 1 };
  if (mem.length < this.cfg.memCap) { mem.push(m); return; }
  let wi = 0, wv = Infinity;
  for (let i = 0; i < mem.length; i++) { const v = memEff(mem[i], now); if (v < wv) { wv = v; wi = i; } }
  if (wv < s) mem[wi] = m;
};
let MP = 0, MN = 0; // scratch for memAbout
Sim.prototype.memAbout = function (a, id) {
  MP = 0; MN = 0;
  const mem = a.memory, now = this.tick;
  for (let i = 0; i < mem.length; i++) {
    const m = mem[i];
    if (m.other !== id) continue;
    const e = memEff(m, now);
    MP += MEM_POS[m.type] * e; MN += MEM_NEG[m.type] * e;
  }
};
Sim.prototype.dangerNear = function (a, x, y) {
  let s = 0; const mem = a.memory, now = this.tick;
  for (let i = 0; i < mem.length; i++) {
    const m = mem[i];
    if (m.type !== M_DANGER && m.type !== M_ATTACKED_BY && m.type !== M_CONTEST_LOST) continue;
    const dx = m.x - x, dy = m.y - y;
    if (dx * dx + dy * dy < 25) s += memEff(m, now);
  }
  return s;
};

// ---------------- Relationships ----------------
Sim.prototype.relOf = function (a, id) {
  let r = a.rel.get(id);
  if (r) return r;
  if (a.rel.size >= this.cfg.relCap) {
    let wk = -1, wv = Infinity; const t0 = this.cfg.trust0;
    for (const [k, v] of a.rel) {
      const s = Math.abs(v.trust - t0) + v.friend + v.fear + v.rival;
      if (s < wv) { wv = s; wk = k; }
    }
    a.rel.delete(wk);
  }
  r = { trust: this.cfg.trust0, friend: 0, fear: 0, rival: 0, t: this.tick };
  a.rel.set(id, r);
  return r;
};
function bondVal(r) { return 0.6 * r.friend + 0.4 * r.trust - r.rival - 0.8 * r.fear; }
const POS_KO = { [M_GAVE]: '먹이를 나눔', [M_RECEIVED]: '먹이를 받음', [M_COOP]: '협력', [M_FOLLOWED]: '따라감', [M_LED]: '이끎', [M_KIN]: '혈연', [M_CONTRIB]: '저장고 기여' };
// strongest positive memory `owner` holds about `id` → [strength, label]
function posMemory(owner, id, now) {
  let sum = 0, bestE = 0, label = '';
  for (const m of owner.memory) if (m.other === id && MEM_POS[m.type]) { const e = memEff(m, now); sum += e; if (e > bestE) { bestE = e; label = POS_KO[m.type]; } }
  return [sum, label];
}
function relAdd(r, dt, df, dfe, dr, now) {
  r.trust = clamp01(r.trust + dt); r.friend = clamp01(r.friend + df);
  r.fear = clamp01(r.fear + dfe); r.rival = clamp01(r.rival + dr); r.t = now;
}

// ---------------- Spatial grid ----------------
const NB = new Array(512); const ND = new Float64Array(512);
Sim.prototype.__nb = NB; // read-only access for test instrumentation
Sim.prototype.rebuildGrid = function () {
  const g = this.grid;
  for (let i = 0; i < 256; i++) g[i].length = 0;
  this.occ.fill(0);
  const ag = this.agents;
  for (let i = 0; i < ag.length; i++) {
    const a = ag[i];
    g[((a.y >> 2) << 4) | (a.x >> 2)].push(a);
    const ti = (a.y | 0) * W + (a.x | 0);
    if (this.occ[ti] < 255) this.occ[ti]++;
    a.followers = 0;
  }
  for (let i = 0; i < ag.length; i++) {
    const a = ag[i];
    if (a.action === FOLLOW) { const b = this.idMap.get(a.target); if (b) b.followers++; }
  }
};
Sim.prototype.neighbors = function (x, y, R, self, cap) {
  const lim = cap || 512;
  const g = this.grid, R2 = R * R;
  const c0 = Math.max(0, ((x - R) | 0) >> 2), c1 = Math.min(15, ((x + R) | 0) >> 2);
  const r0 = Math.max(0, ((y - R) | 0) >> 2), r1 = Math.min(15, ((y + R) | 0) >> 2);
  let n = 0;
  for (let cy = r0; cy <= r1; cy++) for (let cx = c0; cx <= c1; cx++) {
    const cell = g[(cy << 4) | cx];
    for (let k = 0; k < cell.length; k++) {
      const b = cell[k];
      if (b === self || !b.alive) continue;
      const dx = b.x - x, dy = b.y - y, d2 = dx * dx + dy * dy;
      if (d2 > R2 || n >= lim) continue;
      NB[n] = b; ND[n] = Math.sqrt(d2); n++;
    }
  }
  return n;
};

// ---------------- Environment ----------------
Sim.prototype.droughtMul = function (x, y) {
  let m = 1;
  for (const d of this.droughts) if (x >= d.x0 && x < d.x1 && y >= d.y0 && y < d.y1) m *= d.mul;
  return m;
};
Sim.prototype.addDrought = function (x0, y0, x1, y1, mul, duration, wipe) {
  this.droughts.push({ x0, y0, x1, y1, mul, until: this.tick + duration });
  if (wipe !== undefined) for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) this.food[y * W + x] *= wipe;
  this.pushLog('env', `가뭄 발생 [${x0},${y0}]-[${x1},${y1}], ${duration}틱 지속`);
  this.emit('drought', { x0, y0, x1, y1, mul, duration });
};
Sim.prototype.envStep = function () {
  const cfg = this.cfg;
  if (this.tick > 0 && this.tick % cfg.seasonLen === 0) {
    let moved = 0;
    for (let k = 0; k < this.patches.length; k++) {
      if (this.rng.next() < cfg.patchMove) { this.patches[k] = this.newPatch(); moved++; }
    }
    if (moved) this.recomputeCap();
    this.pushLog('env', `계절 변화 → ${['봄','여름','가을','겨울'][this.season()]} (먹이 군락 ${moved}곳 이동)`);
  }
  if (this.droughts.length) {
    for (let i = this.droughts.length - 1; i >= 0; i--) if (this.tick >= this.droughts[i].until) {
      this.droughts.splice(i, 1); this.pushLog('env', '가뭄 종료');
    }
  }
  // staggered regrowth: each tile is updated every 4th tick at 4x rate
  const sm = cfg.seasonMul[this.season()] * cfg.regrow * 4;
  const food = this.food, cap = this.cap, hasD = this.droughts.length > 0;
  for (let i = this.tick & 3; i < NT; i += 4) {
    const c = cap[i];
    if (c <= 0) continue;
    const f = food[i];
    if (f >= c) continue;
    let m = sm;
    if (hasD) m *= this.droughtMul(i & 63, i >> 6);
    const nf = f + m * (f + 0.03 * c) * (1 - f / c);
    food[i] = nf < c ? nf : c;
  }
};

// ---------------- Storehouse ----------------
Sim.prototype.deposit = function (a) {
  const cfg = this.cfg, now = this.tick;
  const amt = Math.min(a.carry, cfg.storeCap - this.store);
  if (amt < 0.03) { a.nextDecide = now; return; }
  this.store += amt; a.carry -= amt; a.contrib += amt; a.st.deposits++;
  this.stats.deposits++; this.stats.depositAmt += amt;
  const n = this.neighbors(a.x, a.y, cfg.senseR, a);
  for (let i = 0; i < n; i++) { // witnesses remember who paid in
    const w = NB[i]; this.remember(w, M_CONTRIB, a.id, a.x, a.y, 0.3 + amt);
    relAdd(this.relOf(w, a.id), 0.03, 0.015, 0, 0, now);
  }
  this.pushFx('deposit', a.x, a.y, 0, 0);
  if (!a.hero && a.contrib >= 2) { a.hero = true; this.highlight('hero', `저장고의 기둥: ${nameOf(a.id)} (누적 기여 ${a.contrib.toFixed(1)}, 인출 ${a.taken.toFixed(1)})`, [a.id], a.x, a.y, 2, 'hero' + a.id); }
  this.emit('deposit', { id: a.id, amt });
};
Sim.prototype.withdraw = function (a) {
  const cfg = this.cfg, now = this.tick;
  const take = Math.min(this.store, Math.max(0, a.hunger - 0.05), cfg.storeTake);
  if (take < 0.03) { a.nextDecide = now; if (this.store < 0.15) { this.stats.storeEmpty++; } return; }
  this.store -= take; a.hunger -= take; a.taken += take; a.lastFoodT = now; a.st.withdraws++;
  this.stats.withdraws++; this.stats.withdrawAmt += take;
  const low = 1 - this.store / cfg.storeCap;
  const n = this.neighbors(a.x, a.y, cfg.senseR, a);
  for (let i = 0; i < n; i++) {
    const w = NB[i];
    if (this.isJuv(a) || w.contrib < 0.2 || low < 0.4) continue; // children cannot contribute, so they are never suspected; only people who paid in, and only while the commons is running low
    let seen = 0; for (const m of w.memory) if (m.other === a.id && m.type === M_CONTRIB) seen += memEff(m, now);
    if (seen >= 0.15) continue; // they remember seeing this one contribute
    this.remember(w, M_FREERIDE, a.id, a.x, a.y, 0.4 + 0.5 * low);
    relAdd(this.relOf(w, a.id), -0.1, -0.04, 0, 0.1, now);
    this.stats.accusations++;
    this.highlight('freeride', `무임승차 의심: ${nameOf(w.id)} → ${nameOf(a.id)} (${nameOf(w.id)}는 기여자, ${nameOf(a.id)}의 기여를 본 적 없음 · 저장고 ${this.store.toFixed(1)}/${cfg.storeCap})`, [w.id, a.id], a.x, a.y, 2, 'fr' + a.id);
    this.emit('accuse', { w: w.id, a: a.id, aContrib: a.contrib, aTaken: a.taken });
  }
  this.pushFx('withdraw', a.x, a.y, 0, 0);
  this.emit('withdraw', { id: a.id, amt: take });
};

// ---------------- Signals ----------------
Sim.prototype.signal = function (a, type, strength) {
  this.signals.push({ type, x: a.x, y: a.y, from: a.id, t: this.tick, s: strength });
  if (this.signals.length > 64) this.signals.shift();
  this.stats.signals[type]++;
  a.lastSigT = this.tick;
  this.pushFx('sig' + type, a.x, a.y, 0, 0);
};

// ---------------- Decision (Utility AI) ----------------
Sim.prototype.canRepro = function (a) {
  const c = this.cfg;
  return !this.isJuv(a) && a.energy > 0.6 && a.health > 0.65 && a.hunger < 0.4 && this.tick >= a.reproCD &&
    this.agents.length + this.pendingBirths.length < c.popCap;
};

const SC = new Float64Array(NACT);
Sim.prototype.decide = function (a) {
  const cfg = this.cfg, rng = this.rng, now = this.tick, food = this.food;
  a.st.decisions++;
  const juv = this.isJuv(a), abl = cfg.ablateRel;
  const n = this.neighbors(a.x, a.y, cfg.senseR, a, 24);
  // --- food perception ---
  const cx = a.x | 0, cy = a.y | 0, FR = cfg.foodR;
  let bestV = 0, bfx = -1, bfy = -1, localFood = 0, richF = 0, rx = 0, ry = 0;
  for (let dy = -FR; dy <= FR; dy++) {
    const y = cy + dy; if (y < 0 || y >= H) continue;
    for (let dx = -FR; dx <= FR; dx++) {
      const x = cx + dx; if (x < 0 || x >= W) continue;
      const d2 = dx * dx + dy * dy; if (d2 > FR * FR) continue;
      const i = y * W + x, f = food[i];
      localFood += f;
      if (f > richF) { richF = f; rx = x; ry = y; }
      if (f > 0.15) {
        const self = (dx === 0 && dy === 0) ? 1 : 0;
        const v = f / (1 + 0.35 * Math.sqrt(d2)) / (1 + 0.6 * Math.max(0, this.occ[i] - self));
        if (v > bestV) { bestV = v; bfx = x + 0.5; bfy = y + 0.5; }
      }
    }
  }
  const foodHere = food[cy * W + cx];
  if (richF > 0.8) this.remember(a, M_FOOD, 0, rx + 0.5, ry + 0.5, 0.4 + 0.3 * richF);
  // remembered food spot
  let memV = 0, mfx = -1, mfy = -1;
  for (const m of a.memory) {
    if (m.type !== M_FOOD) continue;
    const d = Math.hypot(m.x - a.x, m.y - a.y);
    if (d < 2.5) continue; // already here; would have been seen
    const v = memEff(m, now) * 0.45 / (1 + 0.06 * d);
    if (v > memV) { memV = v; mfx = m.x; mfy = m.y; }
  }
  // --- signals ---
  let sigV = 0, sfx = -1, sfy = -1, callId = -1, callV = 0;
  const HR2 = cfg.hearR * cfg.hearR;
  for (const s of this.signals) {
    if (s.from === a.id) continue;
    const dx = s.x - a.x, dy = s.y - a.y, d2 = dx * dx + dy * dy;
    if (d2 > HR2) continue;
    const r = abl ? null : a.rel.get(s.from);
    const tr = r ? r.trust : cfg.trust0, fr = r ? r.friend : 0, fe = r ? r.fear : 0;
    const d = Math.sqrt(d2), prox = 1 - d / cfg.hearR;
    this.stats.heard++;
    if (s.type === SIG_FOOD) {
      const w = tr + fr - fe;
      if (w > 0.25) { const v = 0.6 * w / (1 + 0.08 * d); if (v > sigV) { sigV = v; sfx = s.x; sfy = s.y; } }
    } else if (s.type === SIG_ALARM) {
      const al = s.s * (0.3 + tr) * prox * (0.4 + 0.8 * a.F);
      if (al > a.alarm) { a.alarm = clamp01(al); a.dangerX = s.x; a.dangerY = s.y; a.threatId = -1; }
    } else if (s.type === SIG_CALL) {
      const v = fr * prox;
      if (v > callV) { callV = v; callId = s.from; }
    }
  }
  // --- social perception ---
  let threat = 0, threatId = -1, leaderBest = 0, leaderId = -1, leaderD = 0, socialBest = 0, socialId = -1,
    shareBest = 0, shareId = -1, compBest = 0, compId = -1, mateBest = 0, mateId = -1, friends = 0, exposure = 0;
  const elig = this.canRepro(a) && n <= cfg.reproDensity && localFood >= cfg.reproFood;
  const carryOK = a.carry > 0.08;
  let punBest = 0, punId = -1, punishing = false;
  for (let i = 0; i < n; i++) {
    const b = NB[i], d = ND[i];
    const r = abl ? null : a.rel.get(b.id);
    const tr = r ? r.trust : cfg.trust0, fr = r ? r.friend : 0, fe = r ? r.fear : 0, rv = r ? r.rival : 0;
    const prox = 1 - d / cfg.senseR;
    if (abl) { MP = 0; MN = 0; } else this.memAbout(a, b.id);
    const mp = MP, mn = MN;
    // threat
    let th = fe * 0.9 + rv * 0.35 + 0.4 * Math.min(1, mn);
    if (b.action === COMPETE && b.target === a.id) th += 0.7;
    th *= prox;
    if (th > threat) { threat = th; threatId = b.id; }
    if (fr > 0.3) friends++;
    // leader
    if (!(b.action === FOLLOW && b.target === a.id)) {
      let ls = 0.8 * tr + 0.6 * fr + 0.4 * Math.min(1, mp) - rv - 0.8 * fe - 0.5 * mn + 0.05 * Math.min(b.followers, 4);
      if (ls > 0.25 && ls > leaderBest) { leaderBest = ls; leaderId = b.id; leaderD = d; }
    }
    // socialize
    if (b.action !== ESCAPE && b.action !== COMPETE) {
      let ss = (0.1 + fr + 0.3 * tr + 0.2 * Math.min(1, mp) - rv - fe - 0.5 * mn + (b.id === callId ? 0.4 * callV : 0)) / (1 + 0.1 * d);
      if (ss > 0.05 && ss > socialBest) { socialBest = ss; socialId = b.id; }
    }
    // share
    if (carryOK && b.hunger > 0.4) {
      let recip = 0;
      if (!abl) for (const m of a.memory) if (m.other === b.id && m.type === M_RECEIVED) recip += memEff(m, now);
      const kin = !abl && (b.p1 === a.id || b.p2 === a.id || a.p1 === b.id || a.p2 === b.id) ? 0.3 : 0;
      const sh = b.hunger * (0.05 + fr + 0.5 * tr + 0.6 * Math.min(1, recip) + kin) * (1 - rv) * (1 - 0.5 * fe);
      if (sh > shareBest) { shareBest = sh; shareId = b.id; }
    }
    // punish suspected free-riders (only contributors do, and only if the rule is on)
    if (cfg.punish && cfg.storeOn && !juv && !this.isJuv(b) && a.contrib > 0.2 && d < cfg.compR * 1.5 && a.memory.length) {
      let fm = 0; for (const m of a.memory) if (m.other === b.id && m.type === M_FREERIDE) fm += memEff(m, now);
      if (fm > 0.35 && fm > punBest) { punBest = fm; punId = b.id; }
    }
    // compete over food
    if (!juv && d < cfg.compR) {
      const bi = (b.y | 0) * W + (b.x | 0);
      const prize = Math.max(b.action === EAT ? food[bi] : food[bi] * 0.7, b.carry * 1.5);
      if (prize > 0.25) {
        const cs = (0.35 + rv + 0.3 * (1 - tr)) * (1 - fe) * (1 - 0.7 * fr) * (this.isJuv(b) ? 0.2 : 1) * Math.min(1, prize + 0.3);
        if (cs > compBest) { compBest = cs; compId = b.id; }
      }
    }
    // mate
    if (elig && d < 6 && b.alive && this.canRepro(b)) {
      const ms = abl ? 0.3 : fr + 0.5 * tr + 0.3 * Math.min(1, mp) - rv - fe;
      if (ms > 0.15 && ms > mateBest) { mateBest = ms; mateId = b.id; }
    }
    // mere exposure: familiarity grows with peaceful proximity
    if (d < 2.5 && exposure < 3 && fe < 0.2 && rv < 0.2) {
      exposure++;
      const rr = this.relOf(a, b.id);
      rr.friend = clamp01(rr.friend + 0.004 * a.S); rr.t = now;
      if (a.action === EAT && b.action === EAT && rr.friend > 0.2) {
        rr.friend = clamp01(rr.friend + 0.01);
        this.remember(a, M_COOP, b.id, a.x, a.y, 0.3); this.stats.coops++; this.emit('bond', { a: a.id, b: b.id });
      }
    }
  }
  a.threatId = threatId >= 0 && threat >= a.alarm ? threatId : a.threatId;
  if (threatId >= 0 && threat > a.alarm) { const tb = this.idMap.get(threatId); a.dangerX = tb.x; a.dangerY = tb.y; }

  // --- utilities ---
  const h = a.hunger, e = a.energy, hp = a.health, C = a.C, F = a.F, A = a.A, S = a.S;
  const danger = Math.max(threat, a.alarm);
  const capC = cfg.carryCap;
  let foodTx = -1, foodTy = -1, foodV = 0;
  if (bestV > foodV) { foodV = bestV; foodTx = bfx; foodTy = bfy; }
  if (sigV > foodV) { foodV = sigV; foodTx = sfx; foodTy = sfy; }
  if (memV > foodV) { foodV = memV; foodTx = mfx; foodTy = mfy; }
  const bored = Math.min(1, (now - a.lastFoodT) / 800);
  const scarcity = 1 - Math.min(1, localFood / 6);
  const leader = leaderId >= 0 ? this.idMap.get(leaderId) : null;

  SC[EAT] = foodHere > cfg.eatMin ?
    ((h > 0.12 ? 0.25 + 1.25 * h : 0) + (h < 0.45 && a.carry < capC ? 0.35 * S * (1 - a.carry / capC) * Math.min(1, foodHere) : 0)) * (1 - 0.5 * danger) : 0;
  SC[SEARCH] = (h * (0.55 + 0.55 * Math.min(1, foodV * 2.5)) * (foodHere > 0.3 ? 0.15 : 1) + (h > 0.65 ? 0.2 : 0)) * (foodTx >= 0 ? 1 : 0.85);
  SC[EXPLORE] = 0.05 + 0.45 * C * (1 - h) * (0.3 + 0.7 * e) + 0.15 * C * bored;
  SC[REST] = 1.3 * Math.pow(1 - e, 1.5) * (1 - 0.7 * danger) + (hp < 0.7 && h < 0.6 ? 0.4 * (0.7 - hp) : 0) + 0.08 * S * Math.min(friends, 3) / 3;
  SC[FOLLOW] = leader ? (0.25 + 0.75 * S) * 0.7 * Math.min(1.2, leaderBest) * (0.45 + 0.55 * Math.min(1, leaderD / 5)) * (1 - 0.4 * h) +
    ((leader.action === SEARCH || leader.action === EAT) && h > 0.3 ? 0.3 * h * Math.min(1, leaderBest) : 0) : 0;
  SC[SOCIAL] = socialId >= 0 ? (0.1 + 0.9 * S) * 0.8 * (0.3 + Math.min(1, socialBest)) * (1 - h) * (0.4 + 0.6 * e) * (0.4 + 0.6 * Math.min(1, (now - a.lastSocial) / 500)) : 0;
  SC[SHARE] = shareId >= 0 ? 1.2 * Math.min(1, shareBest) * (0.2 + 0.8 * S) * (1 - 0.6 * A) * (1 - 0.7 * h) * Math.min(1, a.carry * 2.5) : 0;
  SC[ESCAPE] = danger > 0.05 ? danger * (0.35 + 1.1 * F) : 0;
  SC[COMPETE] = compId >= 0 && h > 0.35 && now >= a.competeCD ? (foodHere < 0.3 ? 1 : 0.3) * (0.1 + 2.0 * A) * Math.min(1, compBest) * (0.4 + h) * (1 - 0.5 * F) * (0.4 + 0.6 * hp) * (0.6 + scarcity) : 0;
  SC[REPRO] = mateId >= 0 ? 0.9 * Math.min(1, mateBest) * (1 - h) * e * (0.6 + 0.4 * hp) : 0;

  SC[CONTRIB] = 0; SC[WITHDRAW] = 0;
  if (cfg.storeOn) {
    const dSt = Math.hypot(this.storeX - a.x, this.storeY - a.y);
    if (a.carry > 0.08 && !juv) SC[CONTRIB] = 2.0 * Math.min(1, a.carry * 2.5) * (0.05 + 0.95 * S * S) * cfg.storeSeason[this.season()] * (1 - this.store / cfg.storeCap) * (1 - 0.8 * h) * (1 - 0.6 * A) * (1 - 0.6 * danger) / (1 + 0.05 * dSt);
    if (this.store > 0.15 && h > 0.4) {
      const guilt = Math.min(0.9, Math.max(0, a.taken - a.contrib - 0.3) * S * 2.5);
      const wildOK = Math.min(1, foodV * 3); // how promising the known wild food is
      SC[WITHDRAW] = ((h - 0.2) * 2.8 * Math.min(1, this.store / 2) * (0.25 + 0.75 * scarcity) * (1 - 0.7 * wildOK) + Math.max(0, h - 0.7) * 3) * (1 - guilt) * (1 - Math.min(0.7, this.dangerNear(a, this.storeX, this.storeY))) / (1 + 0.006 * dSt);
    }
    if (punId >= 0 && now >= a.competeCD && h < 0.8) {
      const pv = Math.min(1, punBest) * (0.3 + 1.3 * A) * (0.4 + 0.6 * hp) * (1 - 0.5 * F);
      if (pv > SC[COMPETE]) { SC[COMPETE] = pv; compId = punId; punishing = true; }
    }
  }
  // choose: commitment bonus + bounded stochastic noise
  let best = 0, bestS = -1;
  for (let k = 0; k < NACT; k++) {
    let s = SC[k];
    a.scores[k] = s;
    if (s <= 0) continue;
    if (k === a.action) s += cfg.commit;
    s += rng.next() * cfg.noise;
    if (s > bestS) { bestS = s; best = k; }
  }
  const prev = a.action, prevTarget = a.target;
  a.action = best;
  a.target = -1; a.punishFor = -1;
  switch (best) {
    case FOLLOW: a.target = leaderId; break;
    case SOCIAL: a.target = socialId; break;
    case SHARE: a.target = shareId; break;
    case COMPETE: a.target = compId; a.st.initiated++; if (punishing && compId === punId) a.punishFor = punId; break;
    case REPRO: a.target = mateId; break;
    case SEARCH:
      if (foodTx >= 0) { a.tx = foodTx; a.ty = foodTy; }
      else if (prev !== SEARCH || Math.hypot(a.tx - a.x, a.ty - a.y) < 1) this.pickExplore(a, 0.5);
      break;
    case EXPLORE:
      if (prev !== EXPLORE || now > a.exploreT || Math.hypot(a.tx - a.x, a.ty - a.y) < 1) this.pickExplore(a, 1);
      break;
    case ESCAPE: {
      if (a.threatId >= 0) { const tb = this.idMap.get(a.threatId); if (tb) { a.dangerX = tb.x; a.dangerY = tb.y; } }
      if (danger > 0.5 && F > 0.5 && now - a.lastSigT > 60) this.signal(a, SIG_ALARM, danger);
      break;
    }
  }
  if (best === COMPETE && prev === COMPETE && prevTarget === compId) a.st.initiated--;
  // signals
  if (best === EAT && foodHere > 0.6 && localFood > 3 && n > 0 && now - a.lastSigT > 150 && rng.next() < S * (1 - 0.7 * A) * 0.35) {
    this.signal(a, SIG_FOOD, 1);
  } else if (S > 0.5 && now - a.lastSocial > 500 && now - a.lastCallT > 200 && rng.next() < 0.15 * S) {
    this.signal(a, SIG_CALL, 1); a.lastCallT = now;
  }
  if (best !== FOLLOW) a.followT = 0;
  if (best !== SOCIAL) a.socialT = 0;
  a.nextDecide = now + cfg.decideEvery;
  if (this.traceDecisions) this.emit('decide', { a, action: best, target: a.target, n, leaderId, socialId, threatId });
};

Sim.prototype.pickExplore = function (a, rangeMul) {
  const rng = this.rng;
  const base = Math.atan2(a.hy, a.hx);
  let bestS = -Infinity, bx = a.x, by = a.y;
  for (let k = 0; k < 4; k++) {
    const ang = base + (rng.next() - 0.5) * Math.PI * (k < 2 ? 1.0 : 2.0);
    const dist = (4 + rng.next() * (6 + 14 * a.C)) * rangeMul;
    const x = clamp(a.x + Math.cos(ang) * dist, 0.5, W - 0.5), y = clamp(a.y + Math.sin(ang) * dist, 0.5, H - 0.5);
    if (this.type[(y | 0) * W + (x | 0)] === WATER) continue;
    let s = (isVisited(a, x, y) ? 0 : 0.2 + a.C) - this.dangerNear(a, x, y) * (0.5 + a.F) + rng.next() * 0.3;
    if (s > bestS) { bestS = s; bx = x; by = y; }
  }
  a.tx = bx; a.ty = by; a.exploreT = this.tick + 150;
};

// ---------------- Movement ----------------
Sim.prototype.passable = function (x, y) {
  if (x < 0 || y < 0 || x >= W || y >= H) return false;
  return this.type[(y | 0) * W + (x | 0)] !== WATER;
};
const PROBE = [0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 2.2, -2.2];
Sim.prototype.moveDir = function (a, dx, dy, mul) {
  const d = Math.hypot(dx, dy);
  if (d < 1e-6) return 0;
  dx /= d; dy /= d;
  let hx = a.hx * 0.5 + dx * 0.5, hy = a.hy * 0.5 + dy * 0.5;
  const hl = Math.hypot(hx, hy) || 1; hx /= hl; hy /= hl;
  const ti = (a.y | 0) * W + (a.x | 0);
  let sp = this.cfg.speed * (0.6 + 0.4 * a.energy) * mul * (this.type[ti] === FOREST ? 0.75 : 1) * (this.isJuv(a) ? 0.85 : 1);
  for (let k = 0; k < PROBE.length; k++) {
    const ang = PROBE[k] * a.side;
    const c = Math.cos(ang), s = Math.sin(ang);
    const vx = hx * c - hy * s, vy = hx * s + hy * c;
    const nx = a.x + vx * sp, ny = a.y + vy * sp;
    if (this.passable(nx, ny)) {
      a.x = nx; a.y = ny; a.hx = vx; a.hy = vy; a.moved = sp; a.st.dist += sp;
      return sp;
    }
  }
  a.side = -a.side;
  return 0;
};
Sim.prototype.moveTo = function (a, tx, ty, mul) {
  const dx = tx - a.x, dy = ty - a.y, d = Math.hypot(dx, dy);
  if (d < 0.08) return d;
  const step = this.cfg.speed * mul;
  if (d < step) { if (this.passable(tx, ty)) { a.x = tx; a.y = ty; a.moved = d; a.st.dist += d; } return 0; }
  this.moveDir(a, dx, dy, mul);
  return d;
};

// ---------------- Action execution ----------------
Sim.prototype.act = function (a) {
  const cfg = this.cfg, now = this.tick;
  a.moved = 0;
  let running = false;
  switch (a.action) {
    case EXPLORE: {
      const d = this.moveTo(a, a.tx, a.ty, 1);
      if (d < 0.5) a.nextDecide = Math.min(a.nextDecide, now + 1);
      break;
    }
    case SEARCH: {
      const d = this.moveTo(a, a.tx, a.ty, 1.1);
      if (d < 0.6) a.nextDecide = Math.min(a.nextDecide, now + 1);
      break;
    }
    case EAT: {
      const i = (a.y | 0) * W + (a.x | 0);
      const f = this.food[i];
      if (f <= cfg.eatMin * 0.5) { a.nextDecide = now; break; }
      const amt = Math.min(f, cfg.eatRate);
      this.food[i] = f - amt;
      if (a.hunger > 0.12) a.hunger = Math.max(0, a.hunger - amt);
      else a.carry = Math.min(cfg.carryCap, a.carry + amt * 0.8);
      a.lastFoodT = now;
      break;
    }
    case FOLLOW: {
      const b = this.idMap.get(a.target);
      if (!b) { a.nextDecide = now; break; }
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      if (d > 1.6) this.moveTo(a, b.x - b.hx * 1.2, b.y - b.hy * 1.2, d > 4 ? 1.25 : 1.05);
      else if (b.moved > 0) this.moveDir(a, b.hx, b.hy, 0.9);
      a.followT++;
      if (a.followT % 150 === 0) {
        this.remember(a, M_FOLLOWED, b.id, b.x, b.y, 0.4);
        this.remember(b, M_LED, a.id, a.x, a.y, 0.3);
        const r = this.relOf(a, b.id); relAdd(r, 0.02, 0.01, 0, 0, now);
        const rb = this.relOf(b, a.id); relAdd(rb, 0.005, 0.02, 0, 0, now);
        this.stats.followEpisodes++; this.emit('bond', { a: a.id, b: b.id });
      }
      break;
    }
    case SOCIAL: {
      const b = this.idMap.get(a.target);
      if (!b) { a.nextDecide = now; break; }
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      if (d > 1.2) { this.moveTo(a, b.x, b.y, 1); break; }
      const r = this.relOf(a, b.id); relAdd(r, 0.001, 0.0025 * (0.5 + a.S), 0, 0, now);
      const rb = this.relOf(b, a.id);
      if (rb.fear < 0.3 && rb.rival < 0.3) relAdd(rb, 0.0007, 0.0015 * (0.5 + b.S), 0, 0, now);
      a.lastSocial = now; a.socialT++;
      if (a.socialT === 40) {
        this.remember(a, M_COOP, b.id, a.x, a.y, 0.5); this.remember(b, M_COOP, a.id, b.x, b.y, 0.4);
        this.stats.coops++; this.emit('bond', { a: a.id, b: b.id });
      }
      break;
    }
    case SHARE: {
      const b = this.idMap.get(a.target);
      if (!b || a.carry <= 0.02) { a.nextDecide = now; break; }
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      if (d > 1.1) { if (d > cfg.senseR * 1.5) a.nextDecide = now; else this.moveTo(a, b.x, b.y, 1.1); break; }
      this.doShare(a, b);
      a.nextDecide = now + 1;
      break;
    }
    case ESCAPE: {
      let fx = a.dangerX, fy = a.dangerY;
      if (a.threatId >= 0) { const t = this.idMap.get(a.threatId); if (t) { fx = t.x; fy = t.y; } }
      let dx = a.x - fx, dy = a.y - fy;
      if (Math.abs(dx) + Math.abs(dy) < 1e-3) { dx = a.hx; dy = a.hy; }
      this.moveDir(a, dx, dy, 1.5);
      running = true;
      break;
    }
    case COMPETE: {
      const b = this.idMap.get(a.target);
      if (!b) { a.nextDecide = now; break; }
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      if (d > 6) { a.nextDecide = now; break; }
      if (d > 0.9) { this.moveTo(a, b.x, b.y, 1.25); running = true; break; }
      this.contest(a, b);
      break;
    }
    case CONTRIB: {
      if (Math.hypot(this.storeX - a.x, this.storeY - a.y) > 1.0) { this.moveTo(a, this.storeX, this.storeY, 1.0); break; }
      this.deposit(a); a.nextDecide = now + 1; break;
    }
    case WITHDRAW: {
      if (Math.hypot(this.storeX - a.x, this.storeY - a.y) > 1.0) { this.moveTo(a, this.storeX, this.storeY, 1.1); break; }
      this.withdraw(a); a.nextDecide = now + 1; break;
    }
    case REST: {
      a.energy = Math.min(1, a.energy + cfg.restGain);
      break;
    }
    case REPRO: {
      const b = this.idMap.get(a.target);
      if (!b || !this.canRepro(a)) { a.nextDecide = now; break; }
      const d = Math.hypot(b.x - a.x, b.y - a.y);
      if (d > 1.0) { if (d > 8) a.nextDecide = now; else this.moveTo(a, b.x, b.y, 1); break; }
      const rb = b.rel.get(a.id);
      const will = cfg.ablateRel ? 1 : rb ? rb.friend + 0.5 * rb.trust - rb.rival - rb.fear : 0;
      if (this.canRepro(b) && will > 0.1 && b.action !== ESCAPE && b.action !== COMPETE) this.birth(a, b);
      else { a.reproCD = now + 200; a.nextDecide = now; }
      break;
    }
  }
  // metabolism
  const juv = this.isJuv(a);
  const moving = a.moved > 0.001;
  a.hunger = Math.min(1, a.hunger + cfg.hungerRate * (juv ? 0.8 : 1) * (moving ? cfg.moveHunger : 1) * (a.action === REST ? 0.7 : 1));
  if (moving) a.energy -= running ? cfg.runCost : cfg.moveCost;
  else if (a.action !== REST) a.energy += cfg.idleGain;
  if (a.hunger > 0.9) a.energy -= 0.0003;
  a.energy = clamp01(a.energy);
  if (a.hunger >= 0.9) a.health -= cfg.starveDmg * (a.hunger - 0.8) * 5;
  if (a.energy < 0.05) a.health -= cfg.exhaustDmg;
  if (a.hunger < 0.6 && a.energy > 0.25) a.health += cfg.regen * (now - a.born > a.maxAge * 0.8 ? 0.4 : 1);
  a.health = Math.min(1, a.health);
  a.alarm *= 0.985;
  if (a.alarm < 0.02) a.alarm = 0;
  if (moving && (now & 7) === 0) this.markVisited(a);
  a.st.act[a.action]++;
  this.stats.actTicks[a.action]++;
};

Sim.prototype.doShare = function (a, b) {
  const now = this.tick;
  const hungerB = b.hunger; let owed = 0;
  for (const m of a.memory) if (m.other === b.id && m.type === M_RECEIVED) owed += memEff(m, now);
  const amt = Math.min(a.carry, Math.max(0.05, b.hunger * 0.8));
  const rb = this.relOf(b, a.id), ra = this.relOf(a, b.id);
  const before = { trust: rb.trust, friend: rb.friend };
  b.hunger = Math.max(0, b.hunger - amt); a.carry -= amt;
  relAdd(rb, 0.12 + 0.2 * amt, 0.1 + 0.15 * amt, -0.05, -0.05, now);
  relAdd(ra, 0.02, 0.05, 0, 0, now);
  this.remember(b, M_RECEIVED, a.id, b.x, b.y, 0.6 + amt);
  this.remember(a, M_GAVE, b.id, a.x, a.y, 0.5 + amt);
  a.st.gave++; b.st.got++;
  this.stats.shares++; this.stats.shareAmount += amt;
  this.pushLog('share', `${nameOf(a.id)} → ${nameOf(b.id)} 먹이 공유 (${amt.toFixed(2)})${owed > 0.3 ? ' · 보답' : ''}`);
  this.pushFx('share', a.x, a.y, b.x, b.y);
  if (owed > 0.3) this.highlight('repay', `보답: ${nameOf(a.id)} → ${nameOf(b.id)}, 예전에 받은 먹이를 갚음 (기억 강도 ${owed.toFixed(2)})`, [a.id, b.id], a.x, a.y, 2, 'rp' + a.id + '_' + b.id);
  else if (hungerB > 0.8) this.highlight('rescue', `구조: ${nameOf(a.id)} → ${nameOf(b.id)}, 배고픔 ${hungerB.toFixed(2)}인 개체에게 먹이를 나눔`, [a.id, b.id], a.x, a.y, 2, 'rs' + a.id + '_' + b.id);
  this.emit('share', { giver: a.id, receiver: b.id, amt, before, after: { trust: rb.trust, friend: rb.friend } });
};

Sim.prototype.contest = function (a, b) {
  const rng = this.rng, now = this.tick;
  const rba = b.rel.get(a.id), rab = a.rel.get(b.id);
  const tB = rba ? rba.trust : this.cfg.trust0, fB = rba ? rba.friend : 0, fA = rab ? rab.friend : 0;
  const [pmB, lbB] = b.memory.length ? posMemory(b, a.id, now) : [0, ''], [pmA, lbA] = a.memory.length ? posMemory(a, b.id, now) : [0, ''];
  let grudge = 0;
  for (const m of a.memory) if (m.other === b.id && (m.type === M_ATTACKED_BY || m.type === M_CONTEST_LOST)) grudge += memEff(m, now);
  const pa = (0.4 + a.A) * (0.3 + a.health) * (0.3 + a.energy) * (0.6 + 0.8 * rng.next()) * (this.isJuv(a) ? 0.4 : 1);
  const pb = (0.4 + b.A) * (0.3 + b.health) * (0.3 + b.energy) * (0.6 + 0.8 * rng.next()) * (this.isJuv(b) ? 0.4 : 1) * 1.1;
  const win = pa >= pb ? a : b, lose = win === a ? b : a;
  lose.health -= 0.06 + 0.1 * win.A; win.health -= 0.02;
  a.energy = clamp01(a.energy - 0.05); b.energy = clamp01(b.energy - 0.05);
  lose.lastHitT = now; lose.lastHitBy = win.id;
  relAdd(this.relOf(lose, win.id), -0.2, -0.15, 0.25, 0.15, now);
  relAdd(this.relOf(win, lose.id), -0.1, -0.1, 0, 0.15, now);
  if (win === a) {
    this.remember(a, M_ATTACKED, b.id, a.x, a.y, 0.6);
    this.remember(b, M_ATTACKED_BY, a.id, b.x, b.y, 0.9);
  } else {
    this.remember(a, M_CONTEST_LOST, b.id, a.x, a.y, 0.8);
    this.remember(b, M_CONTEST_WON, a.id, b.x, b.y, 0.5);
    relAdd(this.relOf(b, a.id), -0.05, 0, 0, 0.05, now);
  }
  if (lose.carry > 0) { const take = lose.carry * 0.7; lose.carry -= take; win.carry = Math.min(this.cfg.carryCap, win.carry + take); }
  win.st.won++; lose.st.lost++;
  lose.alarm = 1; lose.threatId = win.id; lose.dangerX = win.x; lose.dangerY = win.y;
  lose.nextDecide = now + 1; win.nextDecide = now + 1;
  a.competeCD = now + 60;
  if (a.punishFor === b.id) {
    this.stats.punishments++;
    let fm = 0; for (const m of a.memory) if (m.other === b.id && m.type === M_FREERIDE) fm += memEff(m, now);
    this.highlight('punish', `처벌: ${nameOf(a.id)} ⚔ ${nameOf(b.id)} (무임승차 의심 기억 ${fm.toFixed(2)}, ${nameOf(a.id)} 기여 ${a.contrib.toFixed(1)} / ${nameOf(b.id)} 기여 ${b.contrib.toFixed(1)}·인출 ${b.taken.toFixed(1)}) → 승자 ${nameOf(win.id)}`, [a.id, b.id], a.x, a.y, 3, 'pn' + a.id + '_' + b.id);
    this.emit('punish', { a: a.id, b: b.id, win: win.id, bContrib: b.contrib, bTaken: b.taken });
  }
  this.signal(lose, SIG_ALARM, 1);
  // witnesses: social learning of fear
  const n = this.neighbors(lose.x, lose.y, 5, null);
  for (let i = 0; i < n; i++) {
    const w = NB[i];
    if (w === a || w === b) continue;
    const rl = w.rel.get(lose.id);
    const fl = rl ? rl.friend : 0;
    w.alarm = Math.max(w.alarm, 0.4 * (0.5 + w.F));
    relAdd(this.relOf(w, win.id), -0.03, 0, 0.05 + 0.1 * fl, 0.05 * fl, now);
    this.remember(w, M_DANGER, win.id, win.x, win.y, 0.3 + 0.3 * fl);
  }
  this.stats.fights++;
  this.pushLog('fight', `${nameOf(a.id)} ⚔ ${nameOf(b.id)} 먹이 경쟁 → 승자 ${nameOf(win.id)}`);
  this.pushFx('fight', lose.x, lose.y, win.x, win.y);
  { const A = nameOf(a.id), B = nameOf(b.id), key = a.id + '_' + b.id;
    if ((tB > 0.55 || fB > 0.35) && pmB > 0.3) this.highlight('betrayal', `배신: ${A} ⚔ ${B} (${B}의 ${A}에 대한 신뢰 ${tB.toFixed(2)}, 우정 ${fB.toFixed(2)}, 좋은 기억: ${lbB} ${pmB.toFixed(2)}) → 승자 ${nameOf(win.id)}`, [a.id, b.id], a.x, a.y, 3, 'bt' + key);
    else if (fA > 0.35 && pmA > 0.3) this.highlight('betrayal', `배신: ${A} ⚔ ${B} (${A}의 ${B}에 대한 우정 ${fA.toFixed(2)}, 좋은 기억: ${lbA} ${pmA.toFixed(2)}) → 승자 ${nameOf(win.id)}`, [a.id, b.id], a.x, a.y, 3, 'bt' + key);
    else if (grudge > 0.3 && win === a) this.highlight('revenge', `복수: ${A} ⚔ ${B}, 이전 패배·공격의 기억(강도 ${grudge.toFixed(2)})을 안고 대결 → 승리`, [a.id, b.id], a.x, a.y, 3, 'rv' + key); }
  this.emit('contest', { a: a.id, b: b.id, win: win.id, x: a.x, y: a.y });
};

Sim.prototype.birth = function (a, b) {
  const cfg = this.cfg, rng = this.rng, now = this.tick;
  const tr = {};
  for (const k of ['C', 'F', 'A', 'S']) {
    const w = rng.next();
    tr[k] = clamp01(w * a[k] + (1 - w) * b[k] + rng.gauss() * cfg.mutation);
  }
  let x = (a.x + b.x) / 2, y = (a.y + b.y) / 2;
  if (!this.passable(x, y)) { x = a.x; y = a.y; }
  const c = this.makeAgent(x, y, tr, Math.max(a.gen, b.gen) + 1, [a.id, b.id]);
  c.hunger = 0.35; c.energy = 0.6; c.health = 0.85;
  for (const p of [a, b]) {
    p.energy = clamp01(p.energy - 0.25); p.hunger = Math.min(1, p.hunger + 0.15); p.reproCD = now + cfg.reproCD; p.kids++;
    relAdd(this.relOf(p, c.id), 0.5 - cfg.trust0, 0.7, 0, 0, now);
    const rc = this.relOf(c, p.id); relAdd(rc, 0.7 - cfg.trust0, 0.6, 0, 0, now);
    this.remember(p, M_KIN, c.id, x, y, 1); this.remember(c, M_KIN, p.id, x, y, 1);
    p.nextDecide = now + 1;
  }
  this.remember(a, M_COOP, b.id, x, y, 0.6); this.remember(b, M_COOP, a.id, x, y, 0.6);
  relAdd(this.relOf(a, b.id), 0.05, 0.1, 0, 0, now); relAdd(this.relOf(b, a.id), 0.05, 0.1, 0, 0, now);
  if (c.gen > this.stats.maxGen) this.highlight('gen', `새 세대: ${c.gen}세대 첫 출생 ${nameOf(c.id)} (부모 ${nameOf(a.id)}·${nameOf(b.id)})`, [c.id], x, y, 2, 'gen' + c.gen);
  this.pendingBirths.push(c);
  this.idMap.set(c.id, c);
  this.stats.births++;
  this.pushLog('birth', `${nameOf(c.id)} 출생 (부모 ${nameOf(a.id)}·${nameOf(b.id)}, ${c.gen}세대)`);
  this.pushFx('birth', x, y, 0, 0);
  this.emit('birth', { id: c.id, p1: a.id, p2: b.id, gen: c.gen });
};

// ---------------- Maintenance ----------------
Sim.prototype.maintain = function (a) {
  const now = this.tick, t0 = this.cfg.trust0;
  for (const [id, r] of a.rel) {
    if (!this.idMap.has(id)) { a.rel.delete(id); continue; }
    r.trust += (t0 - r.trust) * 0.01; r.friend *= 0.985; r.fear *= 0.96; r.rival *= 0.97;
    if (Math.abs(r.trust - t0) + r.friend + r.fear + r.rival < 0.03) a.rel.delete(id);
  }
  const mem = a.memory;
  for (let i = mem.length - 1; i >= 0; i--) if (memEff(mem[i], now) < 0.05) mem.splice(i, 1);
};

// ---------------- Groups (observation, never read by agents) ----------------
Sim.prototype.detectGroups = function () {
  const cfg = this.cfg, ag = this.agents, n = ag.length;
  const idx = new Map(); for (let i = 0; i < n; i++) idx.set(ag[i].id, i);
  const par = new Int32Array(n); for (let i = 0; i < n; i++) par[i] = i;
  const find = (i) => { while (par[i] !== i) { par[i] = par[par[i]]; i = par[i]; } return i; };
  const D2 = cfg.groupDist * cfg.groupDist;
  let bonds = 0, sig = 0;
  for (let i = 0; i < n; i++) {
    const a = ag[i];
    for (const [id, r] of a.rel) {
      if (r.friend > 0.3 || r.trust > 0.5 || r.fear > 0.3 || r.rival > 0.3) sig++;
      if (id <= a.id) continue;
      const j = idx.get(id); if (j === undefined) continue;
      const b = ag[j]; const rb = b.rel.get(a.id); if (!rb) continue;
      const bond = Math.min(bondVal(r), bondVal(rb));
      if (bond < cfg.groupBond) continue;
      bonds++;
      const dx = a.x - b.x, dy = a.y - b.y;
      if (dx * dx + dy * dy > D2) continue;
      const ri = find(i), rj = find(j);
      if (ri !== rj) par[Math.max(ri, rj)] = Math.min(ri, rj);
    }
  }
  this.stats.bonds = bonds; this.stats.sigRels = sig;
  const comps = new Map();
  for (let i = 0; i < n; i++) { const r = find(i); let c = comps.get(r); if (!c) { c = []; comps.set(r, c); } c.push(ag[i]); }
  const newComps = [];
  for (const c of comps.values()) if (c.length >= cfg.groupMin) newComps.push(c);
  // match to old groups by overlap
  const pairs = [];
  newComps.forEach((c, ci) => {
    const cnt = new Map();
    for (const a of c) if (a.group > 0) cnt.set(a.group, (cnt.get(a.group) || 0) + 1);
    for (const [gid, k] of cnt) pairs.push([k, gid, ci]);
  });
  pairs.sort((p, q) => q[0] - p[0] || p[1] - q[1] || p[2] - q[2]);
  const oldById = new Map(this.groups.map(g => [g.id, g]));
  const compId = new Array(newComps.length).fill(-1), oldUsed = new Set();
  for (const [k, gid, ci] of pairs) {
    if (k < 2 || compId[ci] >= 0 || oldUsed.has(gid) || !oldById.has(gid)) continue;
    compId[ci] = gid; oldUsed.add(gid);
  }
  const groups = [];
  newComps.forEach((c, ci) => {
    let gid = compId[ci], g;
    let cx = 0, cy = 0; for (const a of c) { cx += a.x; cy += a.y; } cx /= c.length; cy /= c.length;
    if (gid < 0) {
      gid = this.nextGroupId++;
      const cnt = new Map(); for (const a of c) if (a.group > 0) cnt.set(a.group, (cnt.get(a.group) || 0) + 1);
      let src = -1, sk = 0; for (const [k2, v] of cnt) if (v > sk || (v === sk && k2 < src)) { sk = v; src = k2; }
      if (src > 0 && sk >= 2 && oldUsed.has(src)) {
        if (c.length >= 4) this.highlight('group', `무리 분열: G${gid} (${c.length}마리) ← G${src}`, [c[0].id], cx, cy, 1, 'gs' + gid);
        this.stats.groupSplit++; this.pushLog('group', `무리 G${gid}가 G${src}에서 분리 (${c.length}마리)`);
        this.emit('group', { kind: 'split', id: gid, from: src, size: c.length });
      } else {
        if (c.length >= 4) this.highlight('group', `새 무리 G${gid} 결성 (${c.length}마리): ${c.slice(0, 3).map(x => nameOf(x.id)).join(', ')} 외`, [c[0].id], cx, cy, 1, 'gf' + gid);
        this.stats.groupFormed++; this.pushLog('group', `새 무리 G${gid} 형성 (${c.length}마리)`);
        this.emit('group', { kind: 'formed', id: gid, size: c.length });
      }
      g = { id: gid, born: this.tick, members: [], cx, cy, moved: 0, maxSize: c.length };
    } else {
      const og = oldById.get(gid);
      g = { id: gid, born: og.born, members: [], cx, cy, moved: og.moved + Math.hypot(cx - og.cx, cy - og.cy), maxSize: Math.max(og.maxSize, c.length) };
    }
    for (const a of c) g.members.push(a.id);
    groups.push(g);
  });
  // dissolved / merged
  for (const og of this.groups) {
    if (oldUsed.has(og.id)) continue;
    const dest = new Map();
    const newOf = new Map(); groups.forEach(g => g.members.forEach(id => newOf.set(id, g.id)));
    for (const id of og.members) { const ng = newOf.get(id); if (ng) dest.set(ng, (dest.get(ng) || 0) + 1); }
    let best = -1, bk = 0; for (const [k2, v] of dest) if (v > bk) { bk = v; best = k2; }
    if (best > 0 && bk >= 2) {
      this.stats.groupMerged++; this.pushLog('group', `무리 G${og.id}가 G${best}에 합류`);
      this.emit('group', { kind: 'merged', id: og.id, into: best });
    } else {
      if (og.members.length >= 5) this.highlight('group', `무리 해체: G${og.id} (${og.members.length}마리, ${this.tick - og.born}틱 존속)`, [], og.cx, og.cy, 2, 'gd' + og.id);
      this.stats.groupDissolved++; this.pushLog('group', `무리 G${og.id} 해체 (${this.tick - og.born}틱 존속)`);
      this.emit('group', { kind: 'dissolved', id: og.id, age: this.tick - og.born });
    }
  }
  // membership changes
  const newOf = new Map(); groups.forEach(g => g.members.forEach(id => newOf.set(id, g.id)));
  const alive = new Set(groups.map(g => g.id));
  for (const a of ag) {
    const ng = newOf.get(a.id) || -1;
    if (a.group > 0 && ng !== a.group && alive.has(a.group)) {
      this.stats.leaves++; this.emit('group', { kind: 'leave', agent: a.id, from: a.group, to: ng });
      if (ng < 0) this.pushLog('leave', `${nameOf(a.id)} 무리 G${a.group} 이탈`);
    }
    if (ng > 0 && a.group !== ng) { this.stats.joins++; }
    a.group = ng;
  }
  this.groups = groups;
};

// ---------------- Main step ----------------
Sim.prototype.step = function () {
  const cfg = this.cfg;
  this.envStep();
  if (cfg.storeOn && this.store > 0) { const sp = this.store * cfg.storeDecay; this.store -= sp; this.stats.spoiled += sp; }
  this.rebuildGrid();
  const ag = this.agents;
  for (let i = 0; i < ag.length; i++) {
    const a = ag[i];
    if (!a.alive) continue;
    a.px = a.x; a.py = a.y;
    if (this.tick >= a.nextDecide) this.decide(a);
    this.act(a);
  }
  // signals expire
  while (this.signals.length && this.tick - this.signals[0].t > cfg.sigTTL) this.signals.shift();
  // deaths
  let removed = false, lastFounder = null;
  for (let i = 0; i < ag.length; i++) {
    const a = ag[i];
    let cause = null;
    if (a.health <= 0) cause = (this.tick - a.lastHitT < 30) ? 'fight' : (a.hunger >= 0.9 ? 'starvation' : 'exhaustion');
    else if (this.tick - a.born > a.maxAge) cause = 'age';
    if (cause) {
      a.alive = false; removed = true;
      this.idMap.delete(a.id);
      this.stats.deaths++; this.stats.deathsBy[cause]++;
      this.pushLog('death', `${nameOf(a.id)} 사망 (${{starvation:'굶주림',age:'노화',fight:'싸움',exhaustion:'탈진'}[cause]}, ${((this.tick - a.born) / 600).toFixed(1)}일, ${a.gen}세대)`);
      this.pushFx('death', a.x, a.y, 0, 0);
      { let bf = -1, bv = 0.5; for (const [id, r] of a.rel) if (r.friend > bv && this.idMap.has(id)) { bv = r.friend; bf = id; }
        if (bf > 0) this.highlight('loss', `상실: ${nameOf(a.id)} 사망 (${{ starvation: '굶주림', age: '노화', fight: '싸움', exhaustion: '탈진' }[cause]}), 가장 가까웠던 ${nameOf(bf)} (우정 ${bv.toFixed(2)})`, [bf, a.id], a.x, a.y, 2, 'ls' + a.id);
        if (a.gen === 0) lastFounder = a; }
      this.emit('death', { id: a.id, cause, gen: a.gen, age: this.tick - a.born });
    }
  }
  if (removed) this.agents = ag.filter(a => a.alive);
  if (lastFounder && !this.agents.some(x => x.gen === 0)) this.highlight('era', `세대 교체: 최초 개체들 중 마지막 ${nameOf(lastFounder.id)} 사망 (${(this.tick / 600).toFixed(1)}일째)`, [], lastFounder.x, lastFounder.y, 3, 'era');
  if (this.pendingBirths.length) {
    for (const c of this.pendingBirths) this.addAgent(c);
    this.pendingBirths.length = 0;
  }
  for (let i = 0; i < this.agents.length; i++) {
    const a = this.agents[i];
    if ((this.tick + a.id) % 100 === 0) this.maintain(a);
  }
  if (this.tick % cfg.groupEvery === 0) this.detectGroups();
  if (this.tick % cfg.seriesEvery === 0) this.sample();
  this.tick++;
};

Sim.prototype.sample = function () {
  const ag = this.agents, n = ag.length || 1;
  let e = 0, h = 0, hp = 0;
  const act = new Array(NACT).fill(0);
  for (const a of ag) { e += a.energy; h += a.hunger; hp += a.health; act[a.action]++; }
  let fs = 0; for (let i = 0; i < NT; i++) fs += this.food[i];
  let largest = 0, inGroup = 0;
  for (const g of this.groups) { largest = Math.max(largest, g.members.length); inGroup += g.members.length; }
  const s = this.stats;
  s.series.push({
    t: this.tick, store: this.store, pop: ag.length, e: e / n, h: h / n, hp: hp / n, groups: this.groups.length, inGroup, largest,
    bonds: s.bonds, rels: s.sigRels, food: fs, fights: s.fights, shares: s.shares, births: s.births, deaths: s.deaths, act,
  });
  if (s.series.length > this.cfg.seriesCap) s.series = s.series.filter((_, i) => i % 2 === 0);
};

Sim.prototype.summary = function () {
  const ag = this.agents, n = ag.length || 1;
  let e = 0, h = 0;
  for (const a of ag) { e += a.energy; h += a.hunger; }
  return {
    tick: this.tick, day: this.tick / 600, season: SEASON_NAMES[this.season()],
    total: this.stats.totalEver, alive: ag.length, avgEnergy: e / n, avgHunger: h / n,
    groups: this.groups.length, bonds: this.stats.bonds, rels: this.stats.sigRels,
    births: this.stats.births, deaths: this.stats.deaths, maxGen: this.stats.maxGen,
  };
};

// ---------------- Hash / Serialize ----------------
const _f64 = new Float64Array(1), _u32 = new Uint32Array(_f64.buffer);
Sim.prototype.stateHash = function () {
  let h = 2166136261 >>> 0;
  const mix = (v) => { h ^= v >>> 0; h = Math.imul(h, 16777619) >>> 0; };
  const mixF = (v) => { _f64[0] = v; mix(_u32[0]); mix(_u32[1]); };
  mix(this.tick); mix(this.rng.s); mix(this.agents.length);
  if (this.cfg.storeOn) mixF(this.store);
  for (const a of this.agents) {
    mix(a.id); mixF(a.x); mixF(a.y); mixF(a.hunger); mixF(a.energy); mixF(a.health); mixF(a.carry);
    if (this.cfg.storeOn) { mixF(a.contrib); mixF(a.taken); }
    mix(a.action); mix(a.target + 1); mix(a.rel.size); mix(a.memory.length); mix(a.group + 1);
    for (const [id, r] of a.rel) { mix(id); mixF(r.trust); mixF(r.friend); mixF(r.fear); mixF(r.rival); }
  }
  const fu = new Uint32Array(this.food.buffer);
  for (let i = 0; i < fu.length; i++) mix(fu[i]);
  return ('00000000' + h.toString(16)).slice(-8);
};

function f32ToB64(arr) {
  const u8 = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
function b64ToU8(b) { const s = atob(b); const u8 = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i); return u8; }

const AGENT_SPECIAL = { memory: 1, rel: 1, st: 1, visited: 1, scores: 1 };
Sim.prototype.serialize = function () {
  const agents = this.agents.map(a => {
    const o = {};
    for (const k in a) if (!AGENT_SPECIAL[k]) o[k] = a[k];
    o.memory = a.memory.map(m => [m.type, m.other, m.x, m.y, m.t, m.s, m.n]);
    o.rel = Array.from(a.rel, ([id, r]) => [id, r.trust, r.friend, r.fear, r.rival, r.t]);
    o.st = a.st; o.visited = Array.from(a.visited);
    return o;
  });
  return {
    format: 'emergent-v1', seed: this.seed, cfg: this.cfgOverrides, tick: this.tick, rng: this.rng.s,
    nextId: this.nextId, nextGroupId: this.nextGroupId, store: this.store,
    food: f32ToB64(this.food), patches: this.patches, droughts: this.droughts, signals: this.signals,
    groups: this.groups, log: this.log, story: this.story, storyN: this.storyN, stats: this.stats, agents,
  };
};
function deserialize(o) {
  if (!o || o.format !== 'emergent-v1') throw new Error('Unknown save format');
  const sim = new Sim(o.seed, o.cfg);
  sim.tick = o.tick; sim.rng.s = o.rng; sim.nextId = o.nextId; sim.nextGroupId = o.nextGroupId; sim.store = o.store || 0;
  sim.food = new Float32Array(b64ToU8(o.food).buffer);
  sim.patches = o.patches; sim.recomputeCap();
  sim.droughts = o.droughts; sim.signals = o.signals; sim.groups = o.groups; sim.log = o.log; sim.stats = o.stats; sim.story = o.story || []; sim.storyN = o.storyN || 0;
  for (const s of o.agents) {
    const a = {};
    for (const k in s) if (!AGENT_SPECIAL[k]) a[k] = s[k];
    a.memory = s.memory.map(m => ({ type: m[0], other: m[1], x: m[2], y: m[3], t: m[4], s: m[5], n: m[6] }));
    a.rel = new Map(s.rel.map(r => [r[0], { trust: r[1], friend: r[2], fear: r[3], rival: r[4], t: r[5] }]));
    a.st = s.st; a.visited = Uint8Array.from(s.visited); a.scores = new Float32Array(NACT);
    sim.agents.push(a); sim.idMap.set(a.id, a);
  }
  return sim;
}

function createSim(seed, cfg) { return new Sim(seed, cfg).init(); }

root.Emergent = {
  W, H, NT, GRASS, FOREST, WATER, BARREN, TILE_NAMES, ACT_NAMES, MEM_NAMES, SIG_NAMES, SEASON_NAMES, MEM_TAU,
  EXPLORE, SEARCH, EAT, FOLLOW, SOCIAL, SHARE, ESCAPE, COMPETE, REST, REPRO, CONTRIB, WITHDRAW, NACT,
  M_GAVE, M_RECEIVED, M_ATTACKED_BY, M_ATTACKED, M_CONTEST_LOST, M_CONTEST_WON, M_COOP, M_FOLLOWED, M_LED, M_DANGER, M_FOOD, M_KIN, M_FREERIDE, M_CONTRIB,
  DEFAULT_CFG, nameOf, epithet, RNG, Sim, createSim, deserialize, memEff, visitedCount, bondVal,
};
})(typeof window !== 'undefined' ? window : globalThis);
