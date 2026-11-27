// 진입점: TF 백엔드 준비 → 월드/렌더러/연구소/UI 생성 → 애니메이션 루프
import * as tf from '@tensorflow/tfjs';
import { CONFIG, applyMobileLimits, isMobileDevice, isWebKit } from './config.js';
// iOS/Safari(WebKit)에서 packed 텍스처 셰이더 링크 실패('Failed to link vertex and fragment shaders.') 방지.
// packing을 끄면 추론 +27%·학습 -11%로 느려지므로(실측) WebKit에서만 끈다 (안드로이드·데스크톱은 유지).
if (isWebKit()) tf.env().set('WEBGL_PACK', false);
// 모바일: 쓰지 않는 GPU 텍스처를 쌓아 두지 않고 일정량(64MB) 넘으면 해제 → iOS 탭 메모리 초과 방지
if (isMobileDevice()) tf.env().set('WEBGL_DELETE_TEXTURE_THRESHOLD', 64 * 1024 * 1024);
import { World } from './world/world.js';
import { SceneView } from './render/sceneView.js';
import { Lab } from './sim/lab.js';
import { UI } from './ui/ui.js';

async function boot() {
  // 모바일이면 메모리 한도를 낮춰 탭 강제 새로고침(OOM) 방지 — 월드/연구소 생성 전에 적용
  const mobile = applyMobileLimits();
  if (isMobileDevice()) CONFIG.evo.mobileLite = true;   // 모바일: 자가진화 경량 모드 자동 켜짐 (대시보드에서 끌 수 있음)
  try { await tf.setBackend('webgl'); } catch { await tf.setBackend('cpu'); }
  await tf.ready();
  const world = new World(CONFIG.sim.seed);
  const view = new SceneView(document.getElementById('three'), world);
  const lab = new Lab(view);
  const ui = new UI(lab);
  window.lab = lab; // 디버깅/테스트용
  window.__tf = tf;
  window.__CONFIG = CONFIG; // 테스트가 앱과 같은 설정 객체를 쓰는지 확인용
  ui.toast(`TensorFlow.js 백엔드: ${tf.getBackend()}`, 'info');
  if (mobile) ui.toast(`모바일 모드: 데이터셋 최대 ${CONFIG.data.datasetMax}프레임 · 배치 ${CONFIG.train.batchSize} · NPC ${CONFIG.npc.count}대`, 'warn');
  try { await lab.init(); }
  catch (e) { ui.toast('브라우저 저장소를 사용할 수 없어 이번 세션에서만 유지됩니다: ' + e.message, 'warn'); }

  let last = performance.now();
  let lastRender = 0, lastView = 0;
  const minFrame = 1000 / CONFIG.sim.targetFPS;
  // 성능 조절기: 1초마다 실제 배속을 측정해 목표에 못 미치면 메인 화면 해상도를 낮추고
  // 시뮬레이션 예산을 늘린다. (AI 카메라 센서는 별도 렌더 타깃이라 영향 없음)
  const gov = { t0: performance.now(), sim0: 0, frames: 0, scale: 1, speed: 0, fps: 0, behind: false };
  lab.perf = gov;
  function governor(now) {
    gov.frames++;
    if (now - gov.t0 < 1000) return;
    if (lab.world.time < gov.sim0) { gov.t0 = now; gov.sim0 = lab.world.time; gov.frames = 0; return; }   // 관전 월드 교체 직후
    const wall = (now - gov.t0) / 1000;
    const running = !lab.paused && !lab.blocking;
    gov.speed = (lab.world.time - gov.sim0) / wall;
    gov.fps = gov.frames / wall;
    gov.behind = running && lab.world.time >= gov.sim0 && gov.speed < lab.timeScale * 0.92;
    if (gov.behind && gov.scale > CONFIG.sim.minRenderScale) gov.scale = Math.max(CONFIG.sim.minRenderScale, gov.scale * 0.8);
    else if (!gov.behind && gov.fps > 40 && gov.scale < 1) gov.scale = Math.min(1, gov.scale * 1.15);
    view.setRenderScale(gov.scale);
    lab.frameBudget = gov.behind ? CONFIG.sim.frameBudgetBehindMs : CONFIG.sim.frameBudgetMs;
    gov.t0 = now; gov.sim0 = lab.world.time; gov.frames = 0;
  }
  function loop(now) {
    requestAnimationFrame(loop);
    if (now - lastRender < minFrame - 1) return;
    lastRender = now;
    const dt = (now - last) / 1000;
    last = now;
    const tf0 = performance.now();
    lab.frame(dt);
    lab.prof.frames++;
    lab.prof.add('frameSim', performance.now() - tf0);
    governor(now);
    // 학습 중에는 메인 화면을 낮은 주기로만 그려 GPU를 학습에 양보
    // 목표 배속에 못 미치면 메인 화면을 viewFPSBehind로 제한해 남는 시간을 시뮬레이션에 배정
    const viewInterval = lab.busy && lab.busy.startsWith('train') ? 1000 / CONFIG.train.viewFPSWhileTraining
      : gov.behind ? 1000 / CONFIG.sim.viewFPSBehind : 0;
    if (!view.enabled) {          // 3D 뷰포트 꺼짐: 메인 화면 갱신 없이 센서 패널·상태판만 갱신
      if (now - lastView < 66) return;
      lastView = now;
      const tu0 = performance.now();
      ui.update(now);
      lab.prof.add('ui', performance.now() - tu0);
      return;
    }
    if (now - lastView < viewInterval) return;
    lastView = now;
    const tr0 = performance.now();
    // 메인 화면 동기화 (월드 복원 시 객체가 바뀌므로 lab.world 사용)
    view.world = lab.world;
    view.sync(lab.world);
    if ((lab.mode === 'ppowatch' || lab.mode === 'evotrack') && lab.timeScale > 1) view.snapCamera();   // 고배속 관전: 추적 카메라가 뒤처지지 않게
    view.updateCamera(lab.world, dt);
    const ego = lab.world.ego;
    view.setPredictedPath(lab.predictedPath(), ego.driver === 'ai' ? 0x2f7bff : 0x3aa0ff);
    view.setLidar(ego, lab.lastObs ? lab.lastObs.lidar : null);
    if (lab.mode === 'evotrack') { view.setDestination(null); view.setRoute([]); }   // 코스 관전: 도시 내비 경로 없음
    else if (lab.mode === 'ppowatch') {   // PPO 관전: 관전 환경의 내비 (코스 레벨은 없음)
      const nv = lab.ppoWatch && lab.ppoWatch.env.nav;
      view.setDestination(nv ? nv.destPoint(lab.world) : null);
      if (now - (lab._routeVizT || 0) > 250) { lab._routeVizT = now; view.setRoute(nv ? nv.routePolyline(lab.world) : []); }
    } else {
      view.setDestination(lab.nav.destPoint(lab.world));
      if (now - (lab._routeVizT || 0) > 250) { lab._routeVizT = now; view.setRoute(lab.nav.routePolyline(lab.world)); }
    }
    view.render();
    lab.prof.add('render', performance.now() - tr0);
    const tu0 = performance.now();
    ui.update(now);
    lab.prof.add('ui', performance.now() - tu0);
  }
  requestAnimationFrame(loop);
}

boot().catch((e) => {
  console.error(e);
  document.body.insertAdjacentHTML('beforeend', `<pre style="color:#f66;position:fixed;top:60px;left:10px;z-index:9">초기화 오류: ${e.stack || e}</pre>`);
});
