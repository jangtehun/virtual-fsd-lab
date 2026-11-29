#!/usr/bin/env bash
# 클라우드 노트북(Colab·Kaggle·RunPod) 공통 준비: 저장소 루트에서 실행.  bash python/cloud/setup.sh [--train]
#  - Node 18 이상이 없으면 사용자 디렉터리에 Node 20 바이너리 설치(root 불필요, nodejs.org 접근 필요)
#  - JS 런타임 의존성만 설치(npm ci --omit=dev: @tensorflow/tfjs·three)
#  - Python: 연결 검증은 numpy만 필요. --train이면 SB3 계열(torch는 Colab·Kaggle 기본 설치본 사용)
#  - 마지막에 연결 검증(smoke_bridge) 실행
set -euo pipefail
NODE_VER=20.18.1
if ! command -v node >/dev/null 2>&1 || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]; then
  echo "[setup] Node ${NODE_VER} 설치 (~/.local/node)"
  mkdir -p "$HOME/.local/node"
  curl -fsSL "https://nodejs.org/dist/v${NODE_VER}/node-v${NODE_VER}-linux-x64.tar.xz" | tar -xJ -C "$HOME/.local/node" --strip-components=1
  export PATH="$HOME/.local/node/bin:$PATH"
fi
echo "[setup] node $(node --version), npm $(npm --version)"
npm ci --omit=dev --no-audit --no-fund
PY=${PYTHON:-python3}
"$PY" -m pip install -q "numpy>=1.26"
if [ "${1:-}" = "--train" ]; then "$PY" -m pip install -q stable_baselines3==2.9.2 sb3_contrib==2.9.2 gymnasium==1.4.0 tensorboard; fi
"$PY" python/tests/smoke_bridge.py
