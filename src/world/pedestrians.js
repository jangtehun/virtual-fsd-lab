// 보행자: 각자 담당 횡단보도의 양쪽 보도를 오가며 신호(또는 차량 간격)를 보고 횡단한다.
import { CONFIG } from '../config.js';
import { obbCircle } from '../util/math.js';
import { carBox } from './vehicle.js';

// 다음 위치가 (정지/주행 중) 차량 바로 앞이면 멈춰 선다 (보행자가 차에 걸어 들어가지 않음)
function blockedByCar(world, x, z) {
  for (const c of world.cars) {
    if (!c.alive) continue;
    const dx = c.x - x, dz = c.z - z;
    if (dx * dx + dz * dz > 25) continue;
    if (obbCircle(carBox(c, 0.25), x, z, CONFIG.pedestrians.radius)) return true;
  }
  return false;
}

const P = CONFIG.pedestrians;

export function createPedestrians(network, rng, count = P.count) {
  const peds = [];
  for (let i = 0; i < count; i++) {
    const cw = network.crosswalks[rng.int(network.crosswalks.length)];
    const ped = {
      id: 10000 + i, cw: cw.id, side: rng.chance(0.5) ? 1 : -1,
      state: 'wait', d: 0, u: rng.range(-1, 1), speed: P.walkSpeed * rng.range(0.8, 1.25),
      waitTimer: rng.range(1, 10), x: 0, z: 0, vx: 0, vz: 0, phase: rng.range(0, 6),
    };
    ped.d = ped.side * (network.edge + 1.3);
    placePed(network, ped);
    peds.push(ped);
  }
  return peds;
}

function placePed(network, ped) {
  const cw = network.crosswalks[ped.cw];
  const nx = -cw.tz, nz = cw.tx;
  ped.x = cw.x + nx * ped.d + cw.tx * ped.u;
  ped.z = cw.z + nz * ped.d + cw.tz * ped.u;
}

export function stepPedestrians(world, dt) {
  const net = world.network;
  const farD = net.edge + 1.3;
  for (const ped of world.peds) {
    if (ped.replay) { ped.replay(world.time); continue; }   // 외부 궤적 재생 보행자
    if (ped.dart) { stepDart(world, ped, dt); continue; }
    const cw = net.crosswalks[ped.cw];
    const ox = ped.x, oz = ped.z;
    if (ped.state === 'wait') {
      ped.waitTimer -= dt;
      if (ped.waitTimer <= 0 && canCross(world, ped, cw, (2 * farD) / ped.speed)) {
        ped.state = 'cross';
      } else if (ped.waitTimer <= 0) {
        ped.waitTimer = 0.5;
      }
    } else {
      const target = -ped.side * farD;
      const dir = Math.sign(target - ped.d);
      const cwn = net.crosswalks[ped.cw];
      const nd = ped.d + dir * ped.speed * dt;
      if (!blockedByCar(world, cwn.x - cwn.tz * nd + cwn.tx * ped.u, cwn.z + cwn.tx * nd + cwn.tz * ped.u)) { ped.d = nd; ped.blockT = 0; }
      else if ((ped.blockT = (ped.blockT || 0) + dt) > 1.5) { ped.side = -ped.side; ped.blockT = 0; } // 차가 막고 있으면 되돌아감
      ped.phase += dt * 8;
      if ((dir > 0 && ped.d >= target) || (dir < 0 && ped.d <= target)) {
        ped.d = target; ped.side = -ped.side; ped.state = 'wait';
        ped.waitTimer = world.rng.range(4, 18);
        ped.u = world.rng.range(-1, 1);
      }
    }
    placePed(net, ped);
    ped.vx = (ped.x - ox) / dt; ped.vz = (ped.z - oz) / dt;
  }
}

// 돌발 보행자: 신호·차량 간격을 보지 않고 차도를 가로질러 반대편 보도까지 뛰어감
function stepDart(world, ped, dt) {
  const net = world.network;
  const ox = ped.x, oz = ped.z;
  const nd = ped.d + ped.dirD * ped.speed * dt;
  if (!blockedByCar(world, ped.ox - ped.tz * nd, ped.oz + ped.tx * nd)) { ped.d = nd; ped.blockT = 0; }
  else if ((ped.blockT = (ped.blockT || 0) + dt) > 1.5) { ped.dirD = -ped.dirD; ped.blockT = 0; } // 차가 막고 있으면 되돌아감
  ped.phase += dt * 11;
  ped.x = ped.ox - ped.tz * ped.d; ped.z = ped.oz + ped.tx * ped.d;
  ped.vx = (ped.x - ox) / dt; ped.vz = (ped.z - oz) / dt;
  if (Math.abs(ped.d) > net.edge + 1.5 && Math.sign(ped.d) === ped.dirD) ped.done = true;
}

function canCross(world, ped, cw, crossTime) {
  if (cw.inter) {
    const st = world.lights.state(cw.inter.id, cw.path);
    return st === 'red' && world.lights.redRemaining(cw.inter.id, cw.path) > crossTime + 1.5;
  }
  // 무신호 횡단보도: 접근 차량과의 여유 시간 확인
  const path = world.network.paths[cw.path];
  for (const car of world.cars) {
    if (!car.alive || car.route.path !== cw.path) continue;
    const dist = path.ds(car.s, cw.s, car.route.dir);
    if (dist > -3 && dist < Math.max(14, car.v * 4.0)) return false;
  }
  return true;
}

// 보행자가 차도 위(또는 진입 직전)에 있는지
export function pedOnRoad(world, ped, margin = 0.8) {
  return ped.state === 'cross' || Math.abs(ped.d) < world.network.edge + margin;
}
