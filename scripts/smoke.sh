#!/usr/bin/env bash
# End-to-end check on a small slice with the real retriever: 20 questions per benchmark, 64 RFT questions, 2 GRPO steps.
# Needs data/, data/corpus and data/index built (run_all.sh stages data, corpus, index). Writes to smoke/ only.
#   TRAIN_PY=... RETR_PY=... bash scripts/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python3}; RETR_PY=${RETR_PY:-python3}
export RETRIEVER_URL=${RETRIEVER_URL:-http://127.0.0.1:8000/search} VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p smoke logs
if ! curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; then
  nohup "$RETR_PY" src/retriever.py serve --threads 16 > logs/retriever.log 2>&1 &
  until curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; do sleep 5; done
fi
"$RETR_PY" src/retriever.py query --q "who wrote the song hey jude"
cd smoke && ln -sfn ../data data
run() { flock /tmp/gpu.lock "$TRAIN_PY" "$@"; }
run ../src/eval.py --model Qwen/Qwen3-1.7B --name smoke_start --n 20
run ../src/rft_sample.py --model Qwen/Qwen3-1.7B --out runs/rft_data --n 64 --k 4 --require-search
run ../src/train_sft.py --model Qwen/Qwen3-1.7B --data runs/rft_data/rft.jsonl --out runs/rft --epochs 1
run ../src/rft_sample.py --model runs/rft/merged --out runs/rates --skip 64 --n 64 --k 4 --no-sft
run ../src/train_grpo.py --run grpo --model runs/rft/merged --filter runs/rates/pass_rates.jsonl --steps 2
echo "smoke OK"
