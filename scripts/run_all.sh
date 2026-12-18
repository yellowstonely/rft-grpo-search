#!/usr/bin/env bash
# The whole experiment, resumable: each finished stage leaves runs/.done_<stage> and is skipped next time.
#   TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/run_all.sh
# GPU stages take /tmp/gpu.lock (shared with other jobs on the machine). SEEDS="1 2 3" by default.
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python3}
RETR_PY=${RETR_PY:-python3}
SEEDS=${SEEDS:-"1 2 3"}
START=${START:-Qwen/Qwen3-1.7B}
N_RFT=${N_RFT:-6000}        # questions sampled for RFT data: data/train.jsonl[0:N_RFT]
N_RATES=${N_RATES:-2000}    # fresh questions for the GRPO filters: [N_RFT : N_RFT+N_RATES]
STEPS=${STEPS:-120}         # GRPO rollout batches
EVAL_N=${EVAL_N:-1000}      # questions per benchmark
export RETRIEVER_URL=${RETRIEVER_URL:-http://127.0.0.1:8000/search}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
mkdir -p runs logs results
gpu() { flock /tmp/gpu.lock "$TRAIN_PY" "$@"; }
stage() { local name=$1; shift; if [ -e "runs/.done_$name" ]; then echo "skip $name"; return; fi
          echo "=== $name $(date -Is)"; "$@" 2>&1 | tee "logs/$name.log"; touch "runs/.done_$name"; }

# 1. data, corpus, index (CPU and network; no GPU)
stage data "$RETR_PY" src/data.py
# Optional: download first (hf download ... --local-dir data/raw/...) and the builders read the copies; else they stream.
RAW_CORPUS=data/raw/wiki-18-corpus/wiki-18.jsonl.gz
RAW_INDEX=data/raw/wiki-18-e5-index
stage corpus "$RETR_PY" src/build_corpus.py --out data/corpus $( [ -e $RAW_CORPUS ] && echo --local $RAW_CORPUS )
stage index "$RETR_PY" src/build_index.py --out data/index --probes data/eval/nq.jsonl \
  $( [ -e $RAW_INDEX/part_ab ] && echo --local-dir $RAW_INDEX ) $( [ -e data/index/state.json ] && echo --resume )

# 2. retriever server (CPU), left running in the background
if ! curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; then
  nohup "$RETR_PY" src/retriever.py serve --threads 16 > logs/retriever.log 2>&1 &
  until curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; do sleep 5; done
fi
echo "retriever up"

# 3. the start model: no-search and RAG baselines, the agent with no training, RFT data, GRPO filter
stage baselines gpu src/baselines.py --model "$START" --n "$EVAL_N"
stage eval_start gpu src/eval.py --model "$START" --name start --n "$EVAL_N"
stage rft_data gpu src/rft_sample.py --model "$START" --out runs/rft_data --n "$N_RFT" --k 8 --require-search
stage rates_start gpu src/rft_sample.py --model "$START" --out runs/rates_start --skip "$N_RFT" --n "$N_RATES" --k 8 --no-sft

for s in $SEEDS; do
  # arm 1: RFT alone
  stage rft_s$s gpu src/train_sft.py --model "$START" --data runs/rft_data/rft.jsonl --out runs/rft_s$s --seed $s
  stage eval_rft_s$s gpu src/eval.py --model runs/rft_s$s/merged --name rft_s$s --n "$EVAL_N"
  # arm 2: RFT then GRPO, from this seed's RFT model, on fresh questions it gets sometimes right
  stage rates_rft_s$s gpu src/rft_sample.py --model runs/rft_s$s/merged --out runs/rates_rft_s$s --skip "$N_RFT" --n "$N_RATES" --k 8 --no-sft --seed $((123 + s))
  stage rft_grpo_s$s gpu src/train_grpo.py --run rft_grpo_s$s --model runs/rft_s$s/merged --filter runs/rates_rft_s$s/pass_rates.jsonl --steps "$STEPS" --seed $s
  stage eval_rft_grpo_s$s gpu src/eval.py --model runs/rft_grpo_s$s/merged --name rft_grpo_s$s --n "$EVAL_N"
  # arm 3: GRPO from the start model, same recipe, filtered by the start model's pass rates
  stage grpo_s$s gpu src/train_grpo.py --run grpo_s$s --model "$START" --filter runs/rates_start/pass_rates.jsonl --steps "$STEPS" --seed $s
  stage eval_grpo_s$s gpu src/eval.py --model runs/grpo_s$s/merged --name grpo_s$s --n "$EVAL_N"
done

arm() { local p=$1 out=""; for s in $SEEDS; do out="$out,${p}_s$s"; done; echo "${out#,}"; }
"$RETR_PY" src/stats.py --arms "start=start;rag=rag;grpo=$(arm grpo);rft=$(arm rft);rft_grpo=$(arm rft_grpo)" \
  --pairs "rft_grpo:rft,rft_grpo:grpo,rft:start,grpo:start,rft_grpo:rag" --out results/RESULTS.md
echo "done $(date -Is)"
