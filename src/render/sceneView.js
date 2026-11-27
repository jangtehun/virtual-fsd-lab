// Three.js 렌더링: FSD 스타일 어두운 3D 시각화 + 실험용 차량 가상 카메라 렌더 패스
// 레이어 0: 실제 월드 (메인 카메라 + 센서 카메라 모두 봄)
// 레이어 1: 시각화 전용 오버레이 (예상 경로, LiDAR 빔 등) → 센서 카메라에는 보이지 않음
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { CONFIG } from '../config.js';

const VIZ = 1;
const BLINK_POS = [ // [전후 x, 좌우 z(+ = 차량 오른쪽)] — 앞왼, 앞오, 뒤왼, 뒤오
  [CONFIG.vehicle.length / 2 - 0.05, -CONFIG.vehicle.width / 2 + 0.12], [CONFIG.vehicle.length / 2 - 0.05, CONFIG.vehicle.width / 2 - 0.12],
  [-CONFIG.vehicle.length / 2 + 0.05, -CONFIG.vehicle.width / 2 + 0.12], [-CONFIG.vehicle.length / 2 + 0.05, CONFIG.vehicle.width / 2 - 0.12],
];
// 점멸 위상은 시뮬레이션 시간 기준 (같은 상황이면 같은 카메라 영상 → 결정론 유지)
const blinkLit = (car, t) => car.blinker !== 0 && (t % 0.8) < 0.45;
const lampOn = (car, k, t) => blinkLit(car, t) && (car.blinker === 2 || (car.blinker === -1 ? k % 2 === 0 : k % 2 === 1));
const COLORS = {
  bg: 0x06080b, ground: 0x0b0d10, road: 0x1d2025, sidewalk: 0x2a2d33,
  white: 0xe8ecf2, yellow: 0xf2c230, npc: 0x7d838c, ego: 0xf4f6fa,
  building: 0x14171c, buildingEdge: 0x2b313a, ped: 0xd9dee6, path: 0x2f7bff,
};

export class SceneView {
  constructor(container, world) {
    this.container = container;
    this.world = world;
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: CONFIG.render.antialias, preserveDrawingBuffer: false, powerPreference: 'high-performance' }));
    this.basePixelRatio = Math.min(window.devicePixelRatio || 1, CONFIG.render.maxPixelRatio);
    r.setPixelRatio(this.basePixelRatio);
    r.setClearColor(COLORS.bg);
    container.appendChild(r.domElement);
    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(COLORS.bg, 90, 260);

    this.camera = new THREE.PerspectiveCamera(55, 1, 0.5, 1200);
    this.camera.layers.enable(VIZ);
    this.cameraMode = 'chase';
    this._camPos = new THREE.Vector3(0, 30, 30);
    this._camLook = new THREE.Vector3();

    const cc = CONFIG.sensors.camera;
    this.sensorCam = new THREE.PerspectiveCamera(cc.fov, cc.width / cc.height, 0.3, 160);
    this.sensorCam.layers.set(0);
    this.sensorRT = new THREE.WebGLRenderTarget(cc.width, cc.height, { depthBuffer: true });
    this.sensorRT.texture.colorSpace = THREE.SRGBColorSpace; // 메인 화면과 같은 감마로 (실제 카메라처럼)
    this.sensorBuf = new Uint8Array(cc.width * cc.height * 4);
    // 망원 카메라: 같은 장착 위치, 좁은 화각·약간 위로 → 원거리 신호등 확대
    const tc = CONFIG.sensors.tele;
    this.teleCam = new THREE.PerspectiveCamera(tc.fov, tc.width / tc.height, 0.3, 160);
    this.teleCam.layers.set(0);
    this.teleRT = new THREE.WebGLRenderTarget(tc.width, tc.height, { depthBuffer: true });
    this.teleRT.texture.colorSpace = THREE.SRGBColorSpace;
    this.teleBuf = new Uint8Array(tc.width * tc.height * 4);
    // 자가진화 전용 망원 크롭 렌더 (12×12): 망원 32×32 프레임의 상단 중앙 창만 setViewOffset으로 직접 렌더 → 같은 픽셀, 읽기 1/7
    this.cropCam = this.teleCam.clone();
    this.cropCam.layers.set(0);
    this.cropRT = null; this.cropBuf = null;

    this.scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x111111, 1.4));
    const sun = new THREE.DirectionalLight(0xffffff, 1.3);
    sun.position.set(80, 150, 40);
    this.scene.add(sun);

    const before = new Set(this.scene.children);
    this._buildStatic();
    this._mergeStatic(before);   // 정적 지오메트리 병합 → 드로우콜 감소
    this.cityStatic = this.scene.children.filter((c) => !before.has(c));   // 도시 정적 메시 (코스 관전 시 숨김)
    this.trackGroup = null;
    this.egoMesh = null;
    this._dummy = new THREE.Object3D();
    this._m4 = new THREE.Matrix4();
    this._t4 = new THREE.Matrix4();
    this._buildViz();
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  // 메인 화면 해상도 배율 (성능 조절기). 센서 카메라 렌더 타깃과는 무관
  setRenderScale(scale) {
    const pr = this.basePixelRatio * scale;
    if (Math.abs(pr - this.renderer.getPixelRatio()) > 0.01) { this.renderer.setPixelRatio(pr); this.resize(); }
  }

  resize() {
    const w = this.container.clientWidth || 800, h = this.container.clientHeight || 500;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------ 정적 월드 ----
  _strip(path, d0, d1, y, color, keep, opts = {}) {
    const pos = [], idx = [];
    const n = path.n;
    let v = 0;
    for (let i = 0; i < n; i++) {
      const sA = i * path.spacing, sB = (i + 1) * path.spacing;
      if (keep && !keep(sA, sB)) continue;
      const a0 = path.pointAt(sA, d0), a1 = path.pointAt(sA, d1);
      const b0 = path.pointAt(sB, d0), b1 = path.pointAt(sB, d1);
      pos.push(a0.x, y, a0.z, a1.x, y, a1.z, b0.x, y, b0.z, b1.x, y, b1.z);
      idx.push(v, v + 2, v + 1, v + 1, v + 2, v + 3);
      v += 4;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const m = opts.basic
      ? new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide })
      : new THREE.MeshLambertMaterial({ color, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    this.scene.add(mesh);
    return mesh;
  }

  _buildStatic() {
    const net = this.world.network;
    const W = CONFIG.road.laneWidth, half = net.halfRoad, edge = net.edge;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1400), new THREE.MeshLambertMaterial({ color: COLORS.ground }));
    ground.rotation.x = -Math.PI / 2;
    this.scene.add(ground);

    for (const path of net.paths) {
      const inBox = (s) => {
        const p = path.pointAt(s);
        return net.insideOtherRoad(path.id, p.x, p.z, 0.2);
      };
      const nearCw = (s) => path.crosswalks.some((c) => Math.abs(path.ds(c.s, s)) < 1.8);
      const yRoad = 0.02 + path.id * 0.004;
      this._strip(path, -edge, edge, yRoad, COLORS.road, null);
      // 보도 (교차로 개구부 제외)
      const swKeep = (a, b) => !inBox(a) && !inBox(b) && !inBox((a + b) / 2);
      const swOuter = edge + CONFIG.road.sidewalkWidth;
      this._strip(path, edge, swOuter, 0.12, COLORS.sidewalk, (a, b) => {
        const p = path.pointAt(a, edge + 1), q = path.pointAt(b, edge + 1);
        return !net.insideOtherRoad(path.id, p.x, p.z, 0.6) && !net.insideOtherRoad(path.id, q.x, q.z, 0.6);
      });
      this._strip(path, -swOuter, -edge, 0.12, COLORS.sidewalk, (a, b) => {
        const p = path.pointAt(a, -edge - 1), q = path.pointAt(b, -edge - 1);
        return !net.insideOtherRoad(path.id, p.x, p.z, 0.6) && !net.insideOtherRoad(path.id, q.x, q.z, 0.6);
      });
      const markKeep = (a, b) => !inBox(a) && !inBox(b) && !nearCw(a) && !nearCw(b);
      const yM = 0.045;
      // 노란 이중 중앙선
      this._strip(path, -0.28, -0.12, yM, COLORS.yellow, markKeep, { basic: true });
      this._strip(path, 0.12, 0.28, yM, COLORS.yellow, markKeep, { basic: true });
      // 흰색 바깥 차선
      this._strip(path, half - 0.15, half, yM, COLORS.white, markKeep, { basic: true });
      this._strip(path, -half, -half + 0.15, yM, COLORS.white, markKeep, { basic: true });
      // 흰색 점선 (차선 구분)
      for (let k = 1; k < CONFIG.road.lanesPerDirection; k++) {
        for (const sgn of [-1, 1]) {
          const d = sgn * k * W;
          this._strip(path, d - 0.07, d + 0.07, yM, COLORS.white,
            (a, b) => markKeep(a, b) && (a % 9) < 3, { basic: true });
        }
      }
      // 정지선
      for (const { s, inter } of path.intersections) {
        for (const dir of [-1, 1]) {
          const ss = net.stopLineS(path, s, dir);
          this._strip(path, dir > 0 ? 0.3 : -half, dir > 0 ? half : -0.3, yM, COLORS.white,
            (a) => Math.abs(path.ds(a, ss)) < 0.25, { basic: true });
        }
      }
    }
    // 횡단보도 (지브라)
    const stripeMat = new THREE.MeshBasicMaterial({ color: 0xc9ced6 });
    for (const cw of net.crosswalks) {
      const heading = Math.atan2(cw.tz, cw.tx);
      for (let d = -half + 0.4; d <= half - 0.4; d += 1.1) {
        const m = new THREE.Mesh(new THREE.PlaneGeometry(cw.width, 0.55), stripeMat);
        m.rotation.x = -Math.PI / 2;
        m.rotation.z = -heading;
        m.position.set(cw.x - cw.tz * d, 0.05, cw.z + cw.tx * d);
        this.scene.add(m);
      }
    }
    // 건물
    const bMat = new THREE.MeshLambertMaterial({ color: COLORS.building });
    const eMat = new THREE.LineBasicMaterial({ color: COLORS.buildingEdge });
    for (const b of net.buildings) {
      const g = new THREE.BoxGeometry(b.w, b.h, b.d);
      const m = new THREE.Mesh(g, bMat);
      m.position.set(b.x, b.h / 2, b.z);
      this.scene.add(m);
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), eMat);
      e.position.copy(m.position);
      this.scene.add(e);
    }
    // 신호등
    this.signalHeads = [];
    const poleMat = new THREE.MeshLambertMaterial({ color: 0x3a3f47 });
    const headMat = new THREE.MeshLambertMaterial({ color: 0x0c0d10 });
    for (const inter of net.intersections) {
      for (let p = 0; p < 2; p++) {
        const path = net.paths[p];
        for (const dir of [-1, 1]) {
          // 교차로 건너편 우측 코너에 기둥, 차로 위로 팔(마스트암)
          const sFar = inter.s[p] + dir * (net.boxHalf + 0.8);
          const base = path.pointAt(sFar, dir * (edge + 0.8));
          const head = path.pointAt(sFar, dir * half * 0.5);
          const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 6.2), poleMat);
          pole.position.set(base.x, 3.1, base.z);
          this.scene.add(pole);
          const armLen = Math.hypot(base.x - head.x, base.z - head.z);
          const arm = new THREE.Mesh(new THREE.BoxGeometry(armLen, 0.15, 0.15), poleMat);
          arm.position.set((base.x + head.x) / 2, 6.1, (base.z + head.z) / 2);
          arm.rotation.y = -Math.atan2(head.z - base.z, head.x - base.x);
          this.scene.add(arm);
          const g = new THREE.Group();
          const box = new THREE.Mesh(new THREE.BoxGeometry(0.6, 2.1, 0.8), headMat);
          g.add(box);
          const lamps = {};
          [['red', 0xff2a2a, 0.65], ['yellow', 0xffc21a, 0], ['green', 0x22ff77, -0.65]].forEach(([k, col, y]) => {
            const lm = new THREE.Object3D(); // 램프 위치 표식 → 인스턴스 메시로 변환
            lm.position.set(-0.32, y, 0);
            g.add(lm);
            lamps[k] = { on: new THREE.Color(col), off: new THREE.Color(col).multiplyScalar(0.12) };
            lm.userData.lamp = { head: this.signalHeads.length, key: k };
          });
          g.position.set(head.x, 5.2, head.z);
          // 램프 면(-x 로컬)이 진입 차량을 향하도록: 진행방향(dir) 반대쪽을 바라봄
          const travel = dir > 0 ? head.heading : head.heading + Math.PI;
          g.rotation.y = -travel;
          g.userData.signal = true;
          this.scene.add(g);
          this.signalHeads.push({ inter: inter.id, path: p, lamps, idx: {}, last: null });
        }
      }
    }
  }

  // 정적 메시를 재질별로 하나로 병합하고, 신호 램프는 인스턴스 메시 1개로 그린다
  _mergeStatic(before) {
    const groups = new Map(), lines = new Map(), lamps = [], remove = [];
    const keyOf = (m) => `${m.type}:${m.color.getHexString()}:${m.side}:${m.emissive ? m.emissive.getHexString() : ''}`;
    const take = (obj, store, lineMode) => {
      obj.updateMatrixWorld(true);
      const g = obj.geometry.clone();
      g.applyMatrix4(obj.matrixWorld);
      for (const k of Object.keys(g.attributes)) if (k !== 'position' && (lineMode || k !== 'normal')) g.deleteAttribute(k);
      const key = keyOf(obj.material);
      if (!store.has(key)) store.set(key, { mat: obj.material, list: [] });
      store.get(key).list.push(g);
    };
    for (const obj of [...this.scene.children]) {
      if (before.has(obj)) continue;
      if (obj.userData.signal) {
        obj.updateMatrixWorld(true);
        for (const ch of obj.children) {
          if (ch.userData.lamp) lamps.push({ m: ch.matrixWorld.clone(), ...ch.userData.lamp });
          else take(ch, groups, false);
        }
        remove.push(obj);
      } else if (obj.isLineSegments) { take(obj, lines, true); remove.push(obj); }
      else if (obj.isMesh) { take(obj, groups, false); remove.push(obj); }
    }
    for (const o of remove) { this.scene.remove(o); }
    for (const { mat, list } of groups.values()) {
      const m = new THREE.Mesh(mergeGeometries(list, false), mat);
      m.matrixAutoUpdate = false;
      this.scene.add(m);
    }
    for (const { mat, list } of lines.values()) {
      const m = new THREE.LineSegments(mergeGeometries(list, false), mat);
      m.matrixAutoUpdate = false;
      this.scene.add(m);
    }
    // 램프 = 진입 차량 쪽(-x 로컬)만 향하는 단면 원판: 옆·뒤에서는 보이지 않음 (실제 신호등처럼 정면에서만 색이 보임)
    //  (구형 램프는 박스 앞으로 튀어나와 교차 도로 신호의 반대 색이 옆에서 보였음 → 카메라 신호 인식을 방해)
    const lampMesh = new THREE.InstancedMesh(new THREE.CircleGeometry(0.3, 16).rotateY(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xffffff }), lamps.length);
    lamps.forEach((l, i) => {
      lampMesh.setMatrixAt(i, l.m);
      const h = this.signalHeads[l.head];
      h.idx[l.key] = i;
      lampMesh.setColorAt(i, h.lamps[l.key].off);
    });
    lampMesh.frustumCulled = false;
    this.scene.add(lampMesh);
    this.lampMesh = lampMesh;
  }

  // NPC 차량 / 보행자 인스턴스 메시 (차량 수가 늘어도 드로우콜 일정)
  _initInstances(nNpc, nPed) {
    const V = CONFIG.vehicle;
    const body = new THREE.BoxGeometry(V.length, 0.8, V.width).translate(0, 0.6, 0);
    const cabin = new THREE.BoxGeometry(V.length * 0.5, 0.6, V.width * 0.9).translate(-0.3, 1.25, 0);
    const carGeo = mergeGeometries([body, cabin], false);
    this.npcBody = new THREE.InstancedMesh(carGeo, new THREE.MeshLambertMaterial({ color: COLORS.npc, emissive: 0x000000 }), nNpc);
    const tl = new THREE.BoxGeometry(0.05, 0.15, V.width * 0.8).translate(-V.length / 2 - 0.01, 0.75, 0);
    this.npcBrake = new THREE.InstancedMesh(tl, new THREE.MeshBasicMaterial({ color: 0xffffff }), nNpc);
    const pb = new THREE.CylinderGeometry(0.22, 0.28, 1.2, 8).translate(0, 0.95, 0);
    const ph = new THREE.SphereGeometry(0.2, 10, 8).translate(0, 1.75, 0);
    for (const g of [pb, ph]) g.deleteAttribute('uv');
    this.pedBody = new THREE.InstancedMesh(mergeGeometries([pb, ph], false), new THREE.MeshLambertMaterial({ color: COLORS.ped, emissive: 0x202428 }), nPed);
    this.pedLegs = new THREE.InstancedMesh(new THREE.BoxGeometry(0.12, 0.6, 0.12).translate(0, 0.3, 0), new THREE.MeshLambertMaterial({ color: 0x8a9099 }), nPed * 2);
    this._brakeOn = new THREE.Color(0xff2020); this._brakeOff = new THREE.Color(0x551010);
    // 방향지시등/비상등: 차량당 4개(앞·뒤 × 좌·우) 주황 램프 인스턴스
    this.npcBlink = new THREE.InstancedMesh(new THREE.BoxGeometry(0.22, 0.16, 0.2), new THREE.MeshBasicMaterial({ color: 0xffffff }), nNpc * 4);
    this._blinkOn = new THREE.Color(0xffaa00); this._blinkOff = new THREE.Color(0x2a1a06);
    for (let i = 0; i < nNpc * 4; i++) this.npcBlink.setColorAt(i, this._blinkOff);
    for (const m of [this.npcBody, this.npcBrake, this.pedBody, this.pedLegs, this.npcBlink]) {
      m.frustumCulled = false;
      m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.scene.add(m);
    }
    for (let i = 0; i < nNpc; i++) this.npcBrake.setColorAt(i, this._brakeOff);
    this.npcBrakeState = new Int8Array(nNpc).fill(-1);
    this.nNpc = nNpc; this.nPed = nPed;
  }

  _carMesh(car) {
    const g = new THREE.Group();
    const V = CONFIG.vehicle;
    const isEgo = car.kind === 'ego';
    const bodyMat = new THREE.MeshLambertMaterial({ color: isEgo ? COLORS.ego : COLORS.npc, emissive: isEgo ? 0x1a2a44 : 0x000000 });
    const body = new THREE.Mesh(new THREE.BoxGeometry(V.length, 0.8, V.width), bodyMat);
    body.position.y = 0.6;
    g.add(body);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(V.length * 0.5, 0.6, V.width * 0.9), bodyMat);
    cabin.position.set(-0.3, 1.25, 0);
    g.add(cabin);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.15, V.width * 0.8), new THREE.MeshBasicMaterial({ color: 0x661111 }));
    tl.position.set(-V.length / 2 - 0.01, 0.75, 0);
    g.add(tl);
    g.userData.brake = tl;
    // 방향지시등 램프 (자차)
    g.userData.blinkers = BLINK_POS.map(([x, z]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.16, 0.2), new THREE.MeshBasicMaterial({ color: 0x2a1a06 }));
      m.position.set(x, 0.78, z); g.add(m); return m;
    });
    if (isEgo) {
      // 센서 장착 표시 (지붕 LiDAR)
      const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, 0.25, 16), new THREE.MeshLambertMaterial({ color: 0x2f7bff, emissive: 0x0a2050 }));
      lid.position.set(-0.3, 1.7, 0);
      g.add(lid);
    }
    this.scene.add(g);
    return g;
  }
  _pedMesh() {
    const g = new THREE.Group();
    const mat = new THREE.MeshLambertMaterial({ color: COLORS.ped, emissive: 0x202428 });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.28, 1.2, 8), mat);
    body.position.y = 0.95;
    g.add(body);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.2, 10, 8), mat);
    head.position.y = 1.75;
    g.add(head);
    const legMat = new THREE.MeshLambertMaterial({ color: 0x8a9099 });
    const l1 = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.6, 0.12), legMat);
    const l2 = l1.clone();
    l1.position.set(0, 0.3, 0.1); l2.position.set(0, 0.3, -0.1);
    g.add(l1, l2);
    g.userData.legs = [l1, l2];
    this.scene.add(g);
    return g;
  }

  // -------------------------------------------------------- 시각화 오버레이 ----
  _buildViz() {
    const mk = (color, opacity) => {
      const m = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide }));
      m.layers.set(VIZ); m.frustumCulled = false;
      this.scene.add(m);
      return m;
    };
    this.pathMesh = mk(COLORS.path, 0.55);
    const lg = new THREE.BufferGeometry();
    lg.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(CONFIG.sensors.lidar.rays * 6), 3));
    this.lidarLines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x31d0ff, transparent: true, opacity: 0.22 }));
    this.lidarLines.layers.set(VIZ); this.lidarLines.frustumCulled = false;
    this.scene.add(this.lidarLines);
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(CONFIG.sensors.lidar.rays * 3), 3));
    this.lidarPts = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0x31d0ff, size: 0.5 }));
    this.lidarPts.layers.set(VIZ); this.lidarPts.frustumCulled = false;
    this.scene.add(this.lidarPts);
    this.destBeam = new THREE.Mesh(new THREE.CylinderGeometry(0.6, 0.6, 30, 12, 1, true),
      new THREE.MeshBasicMaterial({ color: 0x2f7bff, transparent: true, opacity: 0.25, depthWrite: false }));
    this.destBeam.layers.set(VIZ);
    this.scene.add(this.destBeam);
    // 내비 경로 (회전 포함) 표시선
    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * 200), 3));
    this.routeLine = new THREE.Line(rg, new THREE.LineBasicMaterial({ color: 0x37e08a, transparent: true, opacity: 0.55 }));
    this.routeLine.layers.set(VIZ); this.routeLine.frustumCulled = false;
    this.scene.add(this.routeLine);
    this.showLidar = true;
  }

  // 파란 예상 경로 (현재 제어 출력으로 굴린 궤적)
  setPredictedPath(points, color) {
    const pos = [], idx = [];
    const w = 0.9;
    for (let i = 0; i < points.length - 1; i++) {
      const [x0, z0] = points[i], [x1, z1] = points[i + 1];
      const dx = x1 - x0, dz = z1 - z0, l = Math.hypot(dx, dz) || 1;
      const nx = -dz / l * w, nz = dx / l * w;
      const v = pos.length / 3;
      pos.push(x0 + nx, 0.07, z0 + nz, x0 - nx, 0.07, z0 - nz, x1 + nx, 0.07, z1 + nz, x1 - nx, 0.07, z1 - nz);
      idx.push(v, v + 2, v + 1, v + 1, v + 2, v + 3);
    }
    const g = this.pathMesh.geometry;
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.attributes.position.needsUpdate = true;
    if (color !== undefined) this.pathMesh.material.color.setHex(color);
  }

  setLidar(ego, lidar) {
    const lp = this.lidarLines.geometry.attributes.position;
    const pp = this.lidarPts.geometry.attributes.position;
    this.lidarLines.visible = this.lidarPts.visible = this.showLidar && !!lidar;
    if (!lidar) return;
    for (let i = 0; i < lidar.dirs.length; i++) {
      const [dx, dz] = lidar.dirs[i];
      const r = lidar.ranges[i];
      const x = lidar.ox + dx * r, z = lidar.oz + dz * r;
      lp.setXYZ(i * 2, lidar.ox, 1.0, lidar.oz);
      lp.setXYZ(i * 2 + 1, x, 0.6, z);
      pp.setXYZ(i, x, 0.6, z);
    }
    lp.needsUpdate = true; pp.needsUpdate = true;
  }

  setRoute(points) {
    const a = this.routeLine.geometry.attributes.position;
    const n = Math.min(points.length, 200);
    for (let i = 0; i < n; i++) a.setXYZ(i, points[i][0], 0.09, points[i][1]);
    this.routeLine.geometry.setDrawRange(0, n);
    a.needsUpdate = true;
  }

  // 자가진화 1단계 코스 관전: 도시 정적 메시를 숨기고 코스 도로(1차선 급커브 폐곡선)를 그린다. net = null이면 도시로 복귀
  setTrackScene(net) {
    if (this.trackGroup) {
      this.scene.remove(this.trackGroup);
      this.trackGroup.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
      this.trackGroup = null;
    }
    for (const o of this.cityStatic) o.visible = !net;
    if (!net) return;
    const g = new THREE.Group(), path = net.paths[0], half = net.halfRoad, edge = net.edge;
    const strip = (d0, d1, y, color, keep, basic) => {
      const pos = [], idx = []; let v = 0;
      for (let i = 0; i < path.n; i++) {
        const sA = i * path.spacing, sB = (i + 1) * path.spacing;
        if (keep && !keep(sA)) continue;
        const a0 = path.pointAt(sA, d0), a1 = path.pointAt(sA, d1), b0 = path.pointAt(sB, d0), b1 = path.pointAt(sB, d1);
        pos.push(a0.x, y, a0.z, a1.x, y, a1.z, b0.x, y, b0.z, b1.x, y, b1.z);
        idx.push(v, v + 2, v + 1, v + 1, v + 2, v + 3); v += 4;
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); geo.setIndex(idx); geo.computeVertexNormals();
      g.add(new THREE.Mesh(geo, basic ? new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }) : new THREE.MeshLambertMaterial({ color, side: THREE.DoubleSide })));
    };
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1400), new THREE.MeshLambertMaterial({ color: COLORS.ground }));
    ground.rotation.x = -Math.PI / 2; g.add(ground);
    strip(-edge, edge, 0.02, COLORS.road);
    strip(edge, edge + 1.5, 0.12, COLORS.sidewalk); strip(-edge - 1.5, -edge, 0.12, COLORS.sidewalk);   // 연석·보도 (LiDAR가 보는 경계)
    strip(-0.28, -0.12, 0.045, COLORS.yellow, null, true); strip(0.12, 0.28, 0.045, COLORS.yellow, null, true);   // 중앙선
    strip(half - 0.15, half, 0.045, COLORS.white, null, true); strip(-half, -half + 0.15, 0.045, COLORS.white, null, true);
    // 다차선 코스: 흰 점선 (3m 칠 · 6m 빔, 노면 반사율 모델과 같은 형상)
    const W = CONFIG.road.laneWidth, nL = net.lanes ?? 1, dash = (s) => ((s % 9) + 9) % 9 < 3;
    for (let k = 1; k < nL; k++) for (const sg of [-1, 1]) strip(sg * k * W - 0.07, sg * k * W + 0.07, 0.045, COLORS.white, dash, true);
    this.scene.add(g);
    this.trackGroup = g;
  }

  setDestination(p) {
    this.destBeam.visible = !!p;
    if (p) this.destBeam.position.set(p.x, 15, p.z);
  }

  // ------------------------------------------------------ 동적 객체 동기화 ----
  sync(world) {
    const nNpc = world.cars.length - 1, nPed = world.peds.length;
    if (!this.npcBody || nNpc > this.nNpc || nPed > this.nPed) {
      if (this.npcBody) for (const m of [this.npcBody, this.npcBrake, this.pedBody, this.pedLegs, this.npcBlink]) { this.scene.remove(m); m.dispose(); }
      // 고장 차량·돌발 보행자가 추가될 여유분 포함
      this._initInstances(Math.max(nNpc, CONFIG.npc.count + 2), Math.max(nPed, CONFIG.pedestrians.count + 3));
    }
    const t = world.time;
    const d = this._dummy;
    let slot = 0, brakeDirty = false;
    for (const car of world.cars) {
      if (car.kind === 'ego') {
        if (!this.egoMesh) this.egoMesh = this._carMesh(car);
        const m = this.egoMesh;
        m.visible = car.alive;
        m.position.set(car.x, 0, car.z);
        m.rotation.y = -car.h;
        m.userData.brake.material.color.setHex(car.controls.brake > 0.05 ? 0xff2020 : 0x551010);
        m.userData.blinkers.forEach((b, k) => b.material.color.setHex(lampOn(car, k, t) ? 0xffaa00 : 0x2a1a06));
        continue;
      }
      d.position.set(car.x, 0, car.z);
      d.rotation.set(0, -car.h, 0);
      d.scale.setScalar(car.alive ? 1 : 0);
      d.updateMatrix();
      this.npcBody.setMatrixAt(slot, d.matrix);
      this.npcBrake.setMatrixAt(slot, d.matrix);
      this.npcBrake.setColorAt(slot, car.controls.brake > 0.05 ? this._brakeOn : this._brakeOff);
      for (let k = 0; k < 4; k++) {
        this.npcBlink.setMatrixAt(slot * 4 + k, this._m4.multiplyMatrices(d.matrix, this._t4.makeTranslation(BLINK_POS[k][0], 0.78, BLINK_POS[k][1])));
        this.npcBlink.setColorAt(slot * 4 + k, lampOn(car, k, t) ? this._blinkOn : this._blinkOff);
      }
      brakeDirty = true;
      slot++;
    }
    for (; slot < this.nNpc; slot++) {
      d.scale.setScalar(0); d.updateMatrix(); this.npcBody.setMatrixAt(slot, d.matrix); this.npcBrake.setMatrixAt(slot, d.matrix);
      for (let k = 0; k < 4; k++) this.npcBlink.setMatrixAt(slot * 4 + k, d.matrix);
    }
    this.npcBody.instanceMatrix.needsUpdate = true;
    this.npcBrake.instanceMatrix.needsUpdate = true;
    this.npcBlink.instanceMatrix.needsUpdate = true;
    this.npcBlink.instanceColor.needsUpdate = true;
    if (brakeDirty) this.npcBrake.instanceColor.needsUpdate = true;
    let i = 0;
    for (const p of world.peds) {
      d.position.set(p.x, 0, p.z);
      // 보행자는 항상 건너갈 방향을 바라봄 (이전 프레임 이력에 의존하지 않아 렌더가 결정론적)
      if (p.dart) d.rotation.set(0, -Math.atan2(p.dirD * p.tx, -p.dirD * p.tz), 0);
      else { const cw = world.network.crosswalks[p.cw]; d.rotation.set(0, -Math.atan2(-p.side * cw.tx, p.side * cw.tz), 0); }
      d.scale.setScalar(1);
      d.updateMatrix();
      this.pedBody.setMatrixAt(i, d.matrix);
      const sw = p.state === 'cross' ? Math.sin(p.phase) * 0.15 : 0;
      this.pedLegs.setMatrixAt(i * 2, this._m4.multiplyMatrices(d.matrix, this._t4.makeTranslation(sw, 0, 0.1)));
      this.pedLegs.setMatrixAt(i * 2 + 1, this._m4.multiplyMatrices(d.matrix, this._t4.makeTranslation(-sw, 0, -0.1)));
      i++;
    }
    for (; i < this.nPed; i++) {   // 사라진 돌발 보행자 슬롯 숨김
      d.scale.setScalar(0); d.updateMatrix();
      this.pedBody.setMatrixAt(i, d.matrix); this.pedLegs.setMatrixAt(i * 2, d.matrix); this.pedLegs.setMatrixAt(i * 2 + 1, d.matrix);
    }
    this.pedBody.instanceMatrix.needsUpdate = true;
    this.pedLegs.instanceMatrix.needsUpdate = true;
    // 색상은 매번 갱신 (업로드 수백 바이트, 캐시 불일치로 인한 비결정성 방지)
    for (const h of this.signalHeads) {
      const st = world.lights.state(h.inter, h.path);
      for (const k of ['red', 'yellow', 'green']) this.lampMesh.setColorAt(h.idx[k], k === st ? h.lamps[k].on : h.lamps[k].off);
    }
    this.lampMesh.instanceColor.needsUpdate = true;
  }

  updateCamera(world, dtReal) {
    const ego = world.ego;
    const c = Math.cos(ego.h), s = Math.sin(ego.h);
    const net = world.network;
    let pos, look;
    if (this.cameraMode === 'chase') {
      pos = new THREE.Vector3(ego.x - c * 10, 5.2, ego.z - s * 10);
      look = new THREE.Vector3(ego.x + c * 14, 0.5, ego.z + s * 14);
    } else if (this.cameraMode === 'top') {
      pos = new THREE.Vector3(ego.x - c * 4, 55, ego.z - s * 4);
      look = new THREE.Vector3(ego.x + c * 6, 0, ego.z + s * 6);
    } else {
      pos = new THREE.Vector3(0, 330, 200);
      look = new THREE.Vector3(0, 0, 10);
    }
    const k = Math.min(1, (dtReal || 0.016) * 5);
    if (this._snap) { this._camPos.copy(pos); this._camLook.copy(look); this._snap = false; }
    this._camPos.lerp(pos, k);
    this._camLook.lerp(look, k);
    this.camera.position.copy(this._camPos);
    this.camera.lookAt(this._camLook);
  }
  snapCamera() { this._snap = true; }

  // 메인 3D 뷰포트 켜기/끄기. 꺼도 같은 렌더러로 센서 카메라 오프스크린 렌더는 계속된다.
  setEnabled(on) {
    this.enabled = on;
    this.renderer.domElement.style.display = on ? '' : 'none';
    if (on) { this.resize(); this.snapCamera(); }
  }

  render() {
    if (this.enabled === false) return;
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.scene, this.camera);
  }

  // 실험용 차량 전방 카메라 렌더 → RGB Uint8Array [광각 W×H×3 | 망원 TW×TH×3] (각각 행 0 = 이미지 상단)
  // mode: false/'full' = 광각 + 망원 32×32, true/'wide' = 광각만, { crop: [r0, c0, h, w] } = 광각 + 망원 h×w 창만 (자가진화)
  renderSensorCamera(ego, out, mode = false) {
    const wideOnly = mode === true || mode === 'wide';
    const crop = mode && typeof mode === 'object' && mode.crop ? mode.crop : null;
    const cc = CONFIG.sensors.camera, tc = CONFIG.sensors.tele;
    const c = Math.cos(ego.h), s = Math.sin(ego.h);
    const fx = ego.x + c * (ego.hl + 0.1), fz = ego.z + s * (ego.hl + 0.1);
    const aim = (cam, pitchDeg) => {
      cam.position.set(fx, cc.mountHeight, fz);
      const pitch = (pitchDeg * Math.PI) / 180;
      cam.lookAt(fx + c * 10, cc.mountHeight + Math.tan(pitch) * 10, fz + s * 10);
    };
    aim(this.sensorCam, cc.pitchDeg);
    aim(this.teleCam, tc.pitchDeg);
    if (crop) aim(this.cropCam, tc.pitchDeg);
    // 시각화용 오버레이/자차 메시는 센서에 보이지 않도록 숨김
    const egoMesh = this.egoMesh;
    const wasVis = egoMesh ? egoMesh.visible : false;
    if (egoMesh) egoMesh.visible = false;
    const fog = this.scene.fog;
    this.scene.fog = null;
    this.renderer.setRenderTarget(this.sensorRT);
    this.renderer.render(this.scene, this.sensorCam);
    this.renderer.readRenderTargetPixels(this.sensorRT, 0, 0, cc.width, cc.height, this.sensorBuf);
    if (crop) {
      const [r0, c0, h, w = h] = crop, key = `${r0},${c0},${h},${w}`;
      if (!this.cropRT || this.cropKey !== key) {
        if (this.cropRT) this.cropRT.dispose();
        this.cropRT = new THREE.WebGLRenderTarget(w, h, { depthBuffer: true });
        this.cropRT.texture.colorSpace = THREE.SRGBColorSpace;
        this.cropBuf = new Uint8Array(w * h * 4); this.cropKey = key;
        this.cropCam.setViewOffset(tc.width, tc.height, c0, r0, w, h);
      }
      this.renderer.setRenderTarget(this.cropRT);
      this.renderer.render(this.scene, this.cropCam);
      this.renderer.readRenderTargetPixels(this.cropRT, 0, 0, w, h, this.cropBuf);
    } else if (!wideOnly) {
      this.renderer.setRenderTarget(this.teleRT);
      this.renderer.render(this.scene, this.teleCam);
      this.renderer.readRenderTargetPixels(this.teleRT, 0, 0, tc.width, tc.height, this.teleBuf);
    }
    this.renderer.setRenderTarget(null);
    this.scene.fog = fog;
    if (egoMesh) egoMesh.visible = wasVis;
    out = out || new Uint8Array((cc.width * cc.height + tc.width * tc.height) * 3);
    const copy = (src, W, H, off) => {
      for (let y = 0; y < H; y++) {
        const srcRow = (H - 1 - y) * W * 4, dstRow = off + y * W * 3;
        for (let x = 0; x < W; x++) {
          out[dstRow + x * 3] = src[srcRow + x * 4];
          out[dstRow + x * 3 + 1] = src[srcRow + x * 4 + 1];
          out[dstRow + x * 3 + 2] = src[srcRow + x * 4 + 2];
        }
      }
    };
    copy(this.sensorBuf, cc.width, cc.height, 0);
    if (crop) {
      // 크롭 픽셀을 망원 32×32 버퍼의 같은 위치에 기록 (나머지 망원 픽셀은 쓰지 않음 → 입력 구성은 동일)
      const [r0, c0, h, w = h] = crop, base = cc.width * cc.height * 3;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const sp = ((h - 1 - y) * w + x) * 4, dp = base + ((r0 + y) * tc.width + c0 + x) * 3;
        out[dp] = this.cropBuf[sp]; out[dp + 1] = this.cropBuf[sp + 1]; out[dp + 2] = this.cropBuf[sp + 2];
      }
    } else if (!wideOnly) copy(this.teleBuf, tc.width, tc.height, cc.width * cc.height * 3);
    return out;
  }

  // 3D 위치 → 화면 좌표 (라벨 오버레이용)
  toScreen(x, y, z) {
    const v = new THREE.Vector3(x, y, z).project(this.camera);
    if (v.z > 1) return null;
    const w = this.container.clientWidth, h = this.container.clientHeight;
    return { x: (v.x * 0.5 + 0.5) * w, y: (-v.y * 0.5 + 0.5) * h };
  }
}
