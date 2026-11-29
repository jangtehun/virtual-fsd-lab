"""기존 TF.js 모델 JSON(layers: W·b base64 float32, 행 = 입력) 읽기 · JS JSPolicy와 같은 순서의 정확 복제 순전파."""
import base64, json
import numpy as np


def load_actor(path):
    J = json.load(open(path))
    layers = []
    for l in J['layers']:
        W = np.frombuffer(base64.b64decode(l['W']), dtype=np.float32).reshape(l['in'], l['out'])
        b = np.frombuffer(base64.b64decode(l['b']), dtype=np.float32)
        layers.append((W, b, l.get('act')))
    return J, layers


def forward_js_exact(layers, x):
    """JSPolicy.forward와 같은 연산 순서: out(float32) += xi*W[i] (double로 계산 후 float32 저장), 0 입력은 건너뜀, tanh는 double 후 float32."""
    inp = np.asarray(x, dtype=np.float32)
    for W, b, act in layers:
        out = b.astype(np.float32).copy()
        for i in range(W.shape[0]):
            xi = float(inp[i])
            if xi == 0.0:
                continue
            out = (out.astype(np.float64) + xi * W[i].astype(np.float64)).astype(np.float32)
        if act == 'tanh':
            out = np.tanh(out.astype(np.float64)).astype(np.float32)
        inp = out
    return inp


def forward_f32(layers, x):
    h = np.asarray(x, dtype=np.float32)
    for W, b, act in layers:
        h = h @ W + b
        if act == 'tanh':
            h = np.tanh(h)
    return h


def save_actor_json(path, layers, log_std, obs_norm, meta=None):
    """기존 웹·JS 형식(모델 JSON)으로 저장: layers [(W[in,out] float32, b float32, act)], logStd, obsNorm{mean,std,count}.
    공식 챔피언·L3 후보 경로에는 쓰지 않는다(호출 측 책임) — 경로가 public/models/ppo-champion.json·ppo-l3-candidate.json이면 거부."""
    import os
    if os.path.basename(path) in ('ppo-champion.json', 'ppo-l3-candidate.json'):
        raise ValueError('공식 모델 파일에는 쓸 수 없습니다: ' + path)
    enc = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()
    o = {'format': 'vfsd-ppo-actor-v1', 'layers': [{'in': int(W.shape[0]), 'out': int(W.shape[1]), 'W': enc(W), 'b': enc(b), 'act': act} for W, b, act in layers],
         'logStd': [float(x) for x in log_std], 'obsNorm': obs_norm, 'obs': {'frame': 45, 'stack': 3}}
    o.update(meta or {})
    json.dump(o, open(path, 'w'))
    return path


def layers_from_torch_mlp(linears, acts):
    """torch.nn.Linear 목록 → [(W[in,out], b, act)] (torch weight[out,in]의 전치)"""
    return [(lin.weight.detach().cpu().numpy().T.astype(np.float32), lin.bias.detach().cpu().numpy().astype(np.float32), a) for lin, a in zip(linears, acts)]
