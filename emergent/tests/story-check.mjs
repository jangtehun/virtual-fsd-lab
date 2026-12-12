// Verifies that story highlights are grounded: each claim must be backed by an earlier, independently recorded event.
import fs from 'node:fs'; import path from 'node:path';
import { loadEngine } from './emergence-tests-lib.mjs';
const E = loadEngine(); const OUT = path.join(path.dirname(new URL(import.meta.url).pathname), 'results');
const SEEDS = [11, 22, 33, 44, 55], T = 20000;
const tot = {}, ok = {}, samples = {}; let allKinds = {};
let betrayBacked = 0, betrayKin = 0, betrayUnbacked = 0;
for (const seed of SEEDS) {
  const sim = E.createSim(seed);
  const shares = [], contests = [], bonds = [];  // independent histories {t,...}
  const kinOf = (a, b) => { const A = sim.idMap.get(a), B = sim.idMap.get(b); return !!(A && B && (A.p1 === b || A.p2 === b || B.p1 === a || B.p2 === a)); };
  sim.hook = (type, d, s) => {
    if (type === 'bond') bonds.push({ a: d.a, b: d.b });
    else if (type === 'share') shares.push({ t: s.tick, g: d.giver, r: d.receiver });
    else if (type === 'contest') contests.push({ t: s.tick, a: d.a, b: d.b, win: d.win });
    else if (type === 'highlight') {
      const e = d; allKinds[e.kind] = (allKinds[e.kind] || 0) + 1;
      if (e.kind === 'repay') { const [a, b] = e.ids; tot.repay = (tot.repay || 0) + 1;
        if (shares.some(x => x.t <= e.t && x.g === b && x.r === a)) ok.repay = (ok.repay || 0) + 1; }
      if (e.kind === 'revenge') { const [a, b] = e.ids; tot.revenge = (tot.revenge || 0) + 1;
        // earlier contest (excluding the current one, which is already pushed) where b beat a
        const prior = contests.some(c => ((c.a === a && c.b === b) || (c.a === b && c.b === a)) && c.win === b);
        if (prior) ok.revenge = (ok.revenge || 0) + 1; }
      if (e.kind === 'betrayal') { const [a, b] = e.ids; tot.betrayal = (tot.betrayal || 0) + 1;
        const pair = (p, q) => (p === a && q === b) || (p === b && q === a);
        if (shares.some(x => pair(x.g, x.r)) || bonds.some(x => pair(x.a, x.b))) betrayBacked++;
        else if (kinOf(a, b)) betrayKin++; else betrayUnbacked++; }
      (samples[e.kind] = samples[e.kind] || []).length < 2 && samples[e.kind].push(e.text);
    }
  };
  for (let t = 0; t < T; t++) sim.step();
}
const res = { seeds: SEEDS, ticks: T, highlightsByKind: allKinds,
  repay: { claimed: tot.repay || 0, backedByEarlierShare: ok.repay || 0 },
  revenge: { claimed: tot.revenge || 0, backedByEarlierLostContest: ok.revenge || 0 },
  betrayal: { claimed: tot.betrayal || 0, backedByEarlierShareOrBondEvent: betrayBacked, backedByKinOnly: betrayKin, unbacked: betrayUnbacked },
  samples };
fs.writeFileSync(path.join(OUT, 'story.json'), JSON.stringify(res, null, 1)); console.log(JSON.stringify(res, null, 1));
