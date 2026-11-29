"""시퀀스 버퍼·숨은 상태 처리 단위 테스트 (합성 데이터, 학습 없음)"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vfsd.seqbuf import SequenceBuffer
from vfsd.bridge import REPO
torch.manual_seed(0); rng = np.random.default_rng(0)
res = {}; ok_all = True
def ok(k, c, d):
    global ok_all
    res[k] = {'pass': bool(c), 'detail': d}; print(('PASS ' if c else 'FAIL ') + k, d); ok_all &= bool(c)
# 합성 에피소드: 관측 0번 채널 = (에피소드 번호, 1번 채널 = 시간 인덱스) → 순서·경계 확인용
buf = SequenceBuffer(); lens = [5, 40, 17, 90, 3]
for k, T in enumerate(lens):
    o = np.zeros((T, 4), np.float32); o[:, 0] = k; o[:, 1] = np.arange(T); o[:, 2:] = rng.normal(size=(T, 2))
    buf.add(o, np.zeros((T, 2)), kind='truncated' if k == 3 else 'terminated')
bx, bm, x, y, m, meta = buf.sample(rng, 256, L=16, B=32)
same_ep = all((x[b, m[b] > 0, 0] == meta[b][0]).all() for b in range(256))
contig = all((np.diff(x[b, m[b] > 0, 1]) == 1).all() for b in range(256))
starts = all(x[b, 0, 1] == meta[b][1] for b in range(256))
burn_ok = all((bx[b, bm[b] > 0, 0] == meta[b][0]).all() and (bm[b].sum() == min(32, meta[b][1])) and (bm[b].sum() == 0 or bx[b, -1, 1] == meta[b][1] - 1) for b in range(256))
ok('chunk_within_episode', same_ep, '표본 구간이 에피소드 경계를 넘지 않음')
ok('chunk_contiguous_order', contig and starts, '구간 안 시간 인덱스가 1씩 증가(순서 보존)')
ok('padding_mask', all(m[b].sum() == min(16, lens[meta[b][0]] - meta[b][1]) for b in range(256)), '꼬리 패딩 마스크 = 남은 길이')
ok('burnin_context', burn_ok, 'burn-in = 같은 에피소드의 직전 문맥(왼쪽 패딩), 에피소드 시작이면 비어 있음')
# 숨은 상태: burn-in을 에피소드 처음부터 하면 연속 주행 상태와 정확히 같다 / 짧으면 근사
lstm = torch.nn.LSTM(4, 16, batch_first=True)
e = torch.from_numpy(buf.eps[3]['obs'])[None]   # 길이 90
with torch.no_grad():
    full, _ = lstm(e)
    s = 60; _, h_full = lstm(e[:, :s]); o_exact, _ = lstm(e[:, s:s + 16], h_full)
    _, h_short = lstm(e[:, s - 8:s]); o_b8, _ = lstm(e[:, s:s + 16], h_short)
    o_zero, _ = lstm(e[:, s:s + 16])
d_exact = float((o_exact - full[:, s:s + 16]).abs().max()); d_b8 = float((o_b8 - full[:, s:s + 16]).abs().max()); d_zero = float((o_zero - full[:, s:s + 16]).abs().max())
ok('hidden_burnin_exact', d_exact < 1e-6, {'burnFromEpisodeStart_maxDiff': d_exact})
ok('hidden_short_burnin_is_approx', d_b8 > 0 and d_b8 < d_zero, {'burn8_maxDiff': d_b8, 'zeroInit_maxDiff': d_zero, 'note': '무작위 LSTM 기준. 학습된 망의 기억 길이에 따라 필요한 burn-in이 달라짐'})
json.dump({'pass': ok_all, 'checks': res}, open(os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', 'seqbuf.json'), 'w'), ensure_ascii=False, indent=1)
print('PASS' if ok_all else 'FAIL'); sys.exit(0 if ok_all else 1)
