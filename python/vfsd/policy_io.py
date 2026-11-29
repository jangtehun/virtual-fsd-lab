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
