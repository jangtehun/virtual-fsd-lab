// NPC 행동 모방 학습 헤드리스 검증
import * as tf from '@tensorflow/tfjs';
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction } from '../src/agents/expert.js';
import { npcFeatures, NPCController } from '../src/agents/npcBrain.js';
import { createNPCModel, extractMLP, NPC_FEAT_N } from '../src/ml/models.js';
import { Dataset } from '../src/ml/dataset.js';
import { train } from '../src/ml/trainer.js';
import { rng } from '../src/util/math.js';

globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);
const dt = CONFIG.sim.dt;
const ds = new Dataset('npc-data', { vecDim: NPC_FEAT_N, cap: 30000 });
const w = new World(7);
// 수집: 전문가가 NPC 운전 + DART 노이즈
const noise = new Map();
const SECS = Number(process.argv[2] || 400);
let tick = 0;
w.npcController = { active: true, computeAll(world, npcs, dt) {
  for (const c of npcs) {
    const a = expertAction(world, c);
    let n = noise.get(c.id) || { t: 0, v: 0 };
    if (n.t <= 0 && rng.next() < CONFIG.data.noiseProb * dt) n = { t: CONFIG.data.noiseDuration, v: rng.gauss() * CONFIG.data.noiseSteer };
    n.t -= dt; noise.set(c.id, n);
    c.controls = { steer: a.steer + (n.t > 0 ? n.v : 0), throttle: a.throttle, brake: a.brake };
    if (tick % 3 === 0) ds.add(null, npcFeatures(world, c), [a.steer, a.throttle, a.brake], a.brake > 0.05 ? 2.5 : 1);
  }
}};
let crashes = 0;
for (; tick < SECS / dt; tick++) {
  const a = expertAction(w, w.ego); w.ego.controls = a; w.step(dt);
  for (const e of w.events) if (e.type === 'collision' && e.car.kind === 'npc') crashes++;
}
console.log('collected', ds.count, 'crashes during noisy collection', crashes);
const model = createNPCModel();
const t0 = Date.now();
const res = await train({ model, kind: 'npc', dataset: ds, epochs: CONFIG.npc.epochs, batchSize: 128, lr: 0.002,
  onEpoch: (r) => { if (r.epoch % 5 === 0) console.log('epoch', r.epoch, r.train.toFixed(5), r.val.toFixed(5)); } });
console.log('train ms', Date.now() - t0);
// 모델 주행 평가
const ctl = new NPCController(); ctl.setModel(extractMLP(model), 1);
const w2 = new World(99); w2.npcController = ctl;
const st = { vehicle: 0, pedestrian: 0, offroad: 0, center: 0, red: 0 }; let dist = 0;
for (let i = 0; i < 600 / dt; i++) {
  const a = expertAction(w2, w2.ego); w2.ego.controls = a; w2.step(dt);
  for (const c of w2.cars) if (c.kind === 'npc' && c.alive) dist += c.v * dt;
  for (const e of w2.events) { if (e.car.kind !== 'npc') continue;
    if (e.type === 'collision') st[e.kind]++; if (e.type === 'centerline') st.center++; if (e.type === 'redlight') st.red++; }
}
console.log('NPC model 600s:', st, 'npc km', (dist / 1000).toFixed(1));
