// ============================================================================
//  사고 기록 + 운전 전문가 피드백
//  AI가 주행하는 동안 최근 몇 초의 (센서 관측, AI 행동, 전문가 정답 레이블)을 링버퍼에 보관.
//  사고/위반이 발생하면:
//   1) AI 행동과 전문가 정답을 비교해 "결정적 순간"과 원인을 분석한 피드백 리포트 생성
//   2) 사고 직전 프레임을 (전문가 레이블과 함께) 학습 데이터에 높은 가중치로 추가
//   3) 사고 몇 초 전 월드 스냅샷을 보관 → 같은 상황을 재연해 전문가 시범 데이터 생성
//  전문가는 레이블만 제공하며 AI 주행 중 차량을 직접 제어하지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';
import { FAIL_LABEL } from './metrics.js';

const REASON_LABEL = {
  cruise: '차선 유지 주행', curve: '커브 감속', follow: '앞차 추종/감속', 'red light': '신호 정지',
  pedestrian: '보행자 양보', emergency: '긴급 제동', turn: '교차로 회전 감속', yield: '비보호 좌회전 양보', hazard: '돌발 장애물 대응',
};
export const WEAKNESS_LABEL = {
  lane: '차선 유지/조향', follow: '앞차 인식·감속', light: '신호등 인식', pedestrian: '보행자 인식',
  curve: '커브 속도 조절', turn: '교차로 회전/양보', hazard: '돌발 장애물 회피', other: '기타',
};

let nextId = 1;

export class IncidentRecorder {
  constructor() {
    this.size = Math.ceil(CONFIG.feedback.preCrashSeconds * CONFIG.sensors.sensorHz);
    this.frames = [];
    this.snaps = [];
    this.lastSnapT = -1e9;
  }
  clear() { this.frames = []; this.snaps = []; this.lastSnapT = -1e9; }

  push(frame) {
    this.frames.push(frame);
    if (this.frames.length > this.size) this.frames.shift();
  }
  maybeSnapshot(world, nav) {
    if (world.time - this.lastSnapT < CONFIG.feedback.snapshotEvery) return;
    this.lastSnapT = world.time;
    this.snaps.push({ t: world.time, snap: world.snapshot(), nav: nav ? nav.getState() : null });
    const keep = Math.ceil((CONFIG.feedback.preCrashSeconds + 2) / CONFIG.feedback.snapshotEvery);
    while (this.snaps.length > keep) this.snaps.shift();
  }
  // 사고 시점보다 sec초 이전의 가장 가까운 스냅샷
  snapshotBefore(now, sec) {
    let best = null;
    for (const s of this.snaps) if (s.t <= now - sec + 0.01) best = s;
    return best || this.snaps[0] || null;
  }

  // 피드백 리포트 생성
  build(type, ctx) {
    const frames = this.frames.slice();
    const now = ctx.time;
    const inc = {
      id: nextId++, at: Date.now(), simTime: now, type, typeLabel: FAIL_LABEL[type] || type,
      modelLabel: ctx.modelLabel, mode: ctx.mode, frames,
      speed: ctx.speed, otherInfo: ctx.otherInfo || '',
    };
    if (!frames.length) { inc.analysis = { advice: ['기록된 프레임이 없어 분석할 수 없습니다.'], weakness: 'other', series: null }; return inc; }

    const series = { t: [], aiS: [], exS: [], aiT: [], exT: [], aiB: [], exB: [] };
    let crit = -1;
    const div = frames.map((f) => Math.abs(f.ai[0] - f.label[0]) * 1.2 + Math.abs(f.ai[2] - f.label[2]) + Math.abs(f.ai[1] - f.label[1]) * 0.5);
    for (const f of frames) {
      series.t.push(f.t - now);
      series.aiS.push(f.ai[0]); series.exS.push(f.label[0]);
      series.aiT.push(f.ai[1]); series.exT.push(f.label[1]);
      series.aiB.push(f.ai[2]); series.exB.push(f.label[2]);
    }
    // 마지막 연속 불일치 구간의 시작 = 결정적 순간
    for (let i = frames.length - 1; i >= 0; i--) {
      if (div[i] > 0.35) crit = i;
      else if (crit >= 0) break;
    }
    if (crit < 0) crit = div.indexOf(Math.max(...div));
    const cf = frames[crit];
    const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
    const n = frames.length;
    const meanDiff = {
      steer: avg(frames.map((f) => Math.abs(f.ai[0] - f.label[0]))),
      throttle: avg(frames.map((f) => Math.abs(f.ai[1] - f.label[1]))),
      brake: avg(frames.map((f) => Math.abs(f.ai[2] - f.label[2]))),
    };
    const advice = [];
    const tCrit = (cf.t - now).toFixed(1);
    const reason = cf.reason;
    let weakness = 'other';
    const near = cf.radarNearest;
    advice.push(`결정적 순간: ${tCrit}초 전, 전문가 판단 = "${REASON_LABEL[reason] || reason}", 속도 ${(cf.v * 3.6).toFixed(0)} km/h`);
    const steerErr = cf.label[0] - cf.ai[0];
    const brakeErr = cf.label[2] - cf.ai[2];
    const turnCtx = type === 'missedturn' || ctx.turning || reason === 'yield' || reason === 'turn' || !!cf.turning;
    const hazardCtx = ctx.hazard || reason === 'hazard';
    if (type === 'missedturn' || (turnCtx && type !== 'redlight' && type !== 'stall' && !hazardCtx)) {
      weakness = 'turn';
      if (reason === 'yield' || (type === 'vehicle' && frames.some((f) => f.reason === 'yield'))) {
        const r = near ? `Radar 최근접 객체 ${near.dist.toFixed(1)}m, 상대속도 ${near.vr.toFixed(1)}m/s` : 'Radar 근접 객체 정보 없음';
        advice.push(`비보호 좌회전 양보 실패: 맞은편 직진 차량이 접근 중일 때 교차로에 진입했습니다 (${r}). 전문가는 제동 ${fmt(cf.label[2])}으로 대기, AI는 가속 ${fmt(cf.ai[1])}.`);
        advice.push('처방: 좌회전 명령 + 맞은편 Radar 접근 속도 → 진입 전 대기, 간격이 충분할 때만 진입하도록 재연 시범을 학습합니다.');
      } else {
        advice.push(`회전 경로 추종 실패: AI 조향 ${fmt(cf.ai[0])} vs 전문가 ${fmt(cf.label[0])}, 속도 ${(cf.v * 3.6).toFixed(0)} km/h (회전 목표 ${(cf.targetSpeed * 3.6).toFixed(0)} km/h).`);
        advice.push('처방: 회전 명령과 경유점 방위 변화 → 회전 전 감속과 충분한 조향을 학습합니다 (회전 구간 재연 시범).');
      }
    } else if (hazardCtx && type !== 'redlight' && type !== 'stall') {
      weakness = 'hazard';
      const what = ctx.otherInfo || (type === 'centerline' || type === 'offroad' || type === 'missedturn' ? '고장 차량을 비켜 가는 중 차로 이탈' : '고장 차량/돌발 보행자 대응 중 사고');
      advice.push(`돌발 상황 대응 실패: ${what}. 전문가는 제동 ${fmt(cf.label[2])}·조향 ${fmt(cf.label[0])}, AI는 제동 ${fmt(cf.ai[2])}·조향 ${fmt(cf.ai[0])}.`);
      advice.push('처방: 정지 물체(Radar 상대속도 = -자차 속도) 감지 시 감속·차로 회피, 차량 앞 사각지대 보행자에 대한 긴급 제동을 학습합니다.');
    } else if (type === 'stall') {
      weakness = 'follow';
      advice.push(`정체: 진행 가능한 상황에서 AI가 출발하지 않았습니다 (전문가 가속 ${fmt(cf.label[1])}, AI 가속 ${fmt(cf.ai[1])}·제동 ${fmt(cf.ai[2])}).`);
      advice.push('처방: 초록불/앞차 출발을 인식해 다시 가속하는 상황을 추가 학습합니다.');
    } else if (type !== 'redlight' && type !== 'pedestrian' && (type === 'offroad' || type === 'centerline' || Math.abs(steerErr) > 0.25 && Math.abs(steerErr) * 1.2 >= Math.abs(brakeErr) && type !== 'vehicle')) {
      weakness = 'lane';
      advice.push(`조향 오류: AI ${fmt(cf.ai[0])} vs 전문가 ${fmt(cf.label[0])} → ${steerErr > 0 ? '오른쪽' : '왼쪽'}으로 더 조향해 차선 중심으로 복귀했어야 합니다.`);
      advice.push('처방: 카메라 차선 인식 강화 → 차선 이탈 복구 데이터(재연 시범)를 추가 학습합니다.');
    } else if (reason === 'follow' || reason === 'emergency' || type === 'vehicle') {
      weakness = 'follow';
      const r = near ? `Radar 최근접 객체 ${near.dist.toFixed(1)}m, 상대속도 ${near.vr.toFixed(1)}m/s` : 'Radar 근접 객체 정보 없음';
      advice.push(`앞차 대응 실패: ${r}. 전문가는 제동 ${fmt(cf.label[2])}·가속 ${fmt(cf.label[1])}, AI는 제동 ${fmt(cf.ai[2])}·가속 ${fmt(cf.ai[1])}.`);
      advice.push('처방: Radar 접근 속도와 LiDAR 전방 거리에 따른 감속을 더 학습합니다.');
    } else if (reason === 'red light' || type === 'redlight') {
      weakness = 'light';
      advice.push(`신호 대응 실패: 전문가는 정지선 앞에서 제동 ${fmt(cf.label[2])}, AI는 가속 ${fmt(cf.ai[1])}·제동 ${fmt(cf.ai[2])}.`);
      advice.push('처방: 카메라에 보이는 적색/황색 신호와 정지선 → 감속 연관을 학습합니다.');
    } else if (reason === 'pedestrian' || type === 'pedestrian') {
      weakness = 'pedestrian';
      advice.push(`보행자 양보 실패: 전문가는 제동 ${fmt(cf.label[2])}을(를) 적용했지만 AI는 ${fmt(cf.ai[2])}.`);
      advice.push('처방: 횡단보도 위 보행자(카메라/LiDAR/Radar) → 정지 행동을 학습합니다.');
    } else if (reason === 'curve') {
      weakness = 'curve';
      advice.push(`커브 진입 속도 과다: 목표 ${(cf.targetSpeed * 3.6).toFixed(0)} km/h, 실제 ${(cf.v * 3.6).toFixed(0)} km/h.`);
      advice.push('처방: 경유점 방위 변화(내비)와 카메라 도로 곡률 → 감속 학습.');
    }
    advice.push(`직전 ${(-series.t[0]).toFixed(1)}초 평균 오차 — 조향 ${meanDiff.steer.toFixed(2)}, 가속 ${meanDiff.throttle.toFixed(2)}, 제동 ${meanDiff.brake.toFixed(2)} (${n}프레임)`);
    inc.analysis = { advice, weakness, critIndex: crit, critT: Number(tCrit), meanDiff, series };
    inc.critImage = cf.img;
    return inc;
  }
}

function fmt(x) { return (x >= 0 ? '+' : '') + x.toFixed(2); }
