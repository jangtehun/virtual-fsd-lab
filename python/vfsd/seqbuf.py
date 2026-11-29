"""LSTM 보조 학습용 시퀀스 버퍼 (설계 검증용 최소 구현).
  - 에피소드 단위 저장: obs[T,O], label[T,A], 종료 종류('terminated' | 'truncated' | 'open'(수집 창이 끊긴 미완 구간))
  - 표본 = 한 에피소드 안의 연속 구간 [s, s+L) — 에피소드 경계를 넘지 않는다(넘으면 숨은 상태가 다른 에피소드로 새어 나감)
  - 숨은 상태 시작값: s == 0 이면 0(에피소드 시작), 아니면 burn-in: 같은 에피소드의 [max(0, s−B), s)를 기울기 없이 먼저 통과
    B ≥ s 이면 에피소드 처음부터 다시 계산하므로 실제 연속 주행의 상태와 정확히 같다(B < s면 근사)
  - 길이가 L보다 짧은 꼬리는 마스크(0)로 채워 손실에서 뺀다
  - DAgger 실패 창(3초 = 45결정)처럼 에피소드 중간에서 잘린 구간은 'open'으로 저장하고 앞 문맥(prefix)을 함께 보관해야 burn-in이 가능"""
import numpy as np


class SequenceBuffer:
    def __init__(self):
        self.eps = []   # dict(obs, label, kind, prefix_obs)

    def add(self, obs, label, kind='terminated', prefix_obs=None):
        self.eps.append(dict(obs=np.asarray(obs, np.float32), label=np.asarray(label, np.float32), kind=kind,
                             prefix=np.zeros((0, np.asarray(obs).shape[1]), np.float32) if prefix_obs is None else np.asarray(prefix_obs, np.float32)))

    def sample(self, rng, batch, L, B):
        """반환: burn[b, B', O], burn_mask, x[b, L, O], y[b, L, A], mask[b, L], meta(에피소드·시작 위치)"""
        O, A = self.eps[0]['obs'].shape[1], self.eps[0]['label'].shape[1]
        x = np.zeros((batch, L, O), np.float32); y = np.zeros((batch, L, A), np.float32); m = np.zeros((batch, L), np.float32)
        bx = np.zeros((batch, B, O), np.float32); bm = np.zeros((batch, B), np.float32); meta = []
        lens = np.array([len(e['obs']) for e in self.eps]); p = lens / lens.sum()   # 결정 단위로 균등(긴 에피소드가 더 자주)
        for b in range(batch):
            k = int(rng.choice(len(self.eps), p=p)); e = self.eps[k]; T = len(e['obs']); s = int(rng.integers(0, T))
            n = min(L, T - s); x[b, :n] = e['obs'][s:s + n]; y[b, :n] = e['label'][s:s + n]; m[b, :n] = 1
            ctx = np.concatenate([e['prefix'], e['obs'][:s]])[-B:] if B > 0 else np.zeros((0, O), np.float32)
            if len(ctx): bx[b, B - len(ctx):] = ctx; bm[b, B - len(ctx):] = 1   # 왼쪽 정렬 패딩: 앞쪽이 비어 있으면 0 상태에서 시작한 것과 같다
            meta.append((k, s))
        return bx, bm, x, y, m, meta
