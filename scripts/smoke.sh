#!/usr/bin/env bash
# End-to-end smoke test on a small slice: 200k passages, 20 questions per benchmark, 2 GRPO steps.
# Writes to smoke/ only. TRAIN_PY=... RETR_PY=... bash scripts/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python3}; RETR_PY=${RETR_PY:-python3}
export RETRIEVER_URL=http://127.0.0.1:8001/search VLLM_USE_FLASHINFER_SAMPLER=0
[ -e data/train.jsonl ] || "$RETR_PY" src/data.py
"$RETR_PY" src/build_corpus.py --out smoke/corpus --limit 200000
"$RETR_PY" src/build_index.py --out smoke/index --limit 200000 --train 50000 --factory IVF1024,PQ96 --n-probes 100
"$RETR_PY" src/retriever.py serve --index smoke/index/ivfpq.faiss --corpus smoke/corpus --vectors smoke/index/vectors_f16.npy --port 8001 > smoke/retriever.log 2>&1 &
SRV=$!; trap "kill $SRV" EXIT
until curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; do sleep 3; done
"$RETR_PY" src/retriever.py query --port 8001 --q "who wrote hey jude"
cd smoke && ln -sfn ../data data && cd ..
( cd smoke && flock /tmp/gpu.lock "$TRAIN_PY" ../src/eval.py --model Qwen/Qwen3-1.7B --name smoke_start --n 20 )
( cd smoke && flock /tmp/gpu.lock "$TRAIN_PY" ../src/rft_sample.py --model Qwen/Qwen3-1.7B --out runs/rft_data --n 64 --k 4 )
( cd smoke && flock /tmp/gpu.lock "$TRAIN_PY" ../src/train_sft.py --model Qwen/Qwen3-1.7B --data runs/rft_data/rft.jsonl --out runs/rft --epochs 1 )
( cd smoke && flock /tmp/gpu.lock "$TRAIN_PY" ../src/rft_sample.py --model runs/rft/merged --out runs/rates --skip 64 --n 64 --k 4 --no-sft )
( cd smoke && flock /tmp/gpu.lock "$TRAIN_PY" ../src/train_grpo.py --run grpo --model runs/rft/merged --filter runs/rates/pass_rates.jsonl --steps 2 )
echo "smoke OK"
