#!/usr/bin/env bash
# Two environments:
#   TRAIN_PY: torch + transformers + trl 1.19 + peft + vllm (generation and training, on the GPU)
#   RETR_PY:  a light CPU venv for the retriever (faiss-cpu, E5 on CPU) and the data/index builders
# Usage: TRAIN_PY=~/venvs/grpo/bin/python bash scripts/setup.sh
set -euo pipefail
RETR_VENV=${RETR_VENV:-$HOME/venvs/retr}
if [ ! -x "$RETR_VENV/bin/python" ]; then
  python3 -m venv "$RETR_VENV"
  "$RETR_VENV/bin/pip" install -q --upgrade pip
  "$RETR_VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
  "$RETR_VENV/bin/pip" install -q -r requirements-retriever.txt
fi
"$RETR_VENV/bin/python" -c "import faiss, torch, transformers, huggingface_hub; print('retriever venv ok: faiss', faiss.__version__, 'torch', torch.__version__)"
TRAIN_PY=${TRAIN_PY:-python3}
"$TRAIN_PY" -c "import trl, vllm, peft, torch; print('train venv ok: trl', trl.__version__, 'vllm', vllm.__version__, 'torch', torch.__version__)"
