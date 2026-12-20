#!/usr/bin/env bash
# Extra arm: RFT on correct episodes with 2 or more searches, then GRPO (3 seeds), same recipe as run_all.sh.
# Episodes are sampled from the start model with a system prompt that asks for several searches (SYSTEM_MULTI in
# src/env.py) and saved under the plain prompt, so the fine-tuned model has to search more than once unprompted.
#   TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/run_multi.sh
# Needs run_all.sh's data, corpus, index and (for the final table) its results. Resumable like run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python3}
RETR_PY=${RETR_PY:-python3}
SEEDS=${SEEDS:-"1 2 3"}
START=${START:-Qwen/Qwen3-1.7B}
N_RFT=${N_RFT:-6000}        # same RFT questions as run_all.sh: data/train.jsonl[0:6000]
N_RATES=${N_RATES:-2000}    # same fresh GRPO questions: [6000:8000]
MIN_KEEP=${MIN_KEEP:-2000}  # if fewer multi-search episodes are kept, sample a second batch from [8000:14000]
STEPS=${STEPS:-120}
EVAL_N=${EVAL_N:-1000}
export RETRIEVER_URL=${RETRIEVER_URL:-http://127.0.0.1:8000/search}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
mkdir -p runs logs results
gpu() { flock /tmp/gpu.lock "$TRAIN_PY" "$@"; }
stage() { local name=$1; shift; if [ -e "runs/.done_$name" ]; then echo "skip $name"; return; fi
          echo "=== $name $(date -Is)"; "$@" 2>&1 | tee "logs/$name.log"; touch "runs/.done_$name"; }

if ! curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; then
  nohup "$RETR_PY" src/retriever.py serve --threads 16 > logs/retriever.log 2>&1 &
  until curl -s -o /dev/null -X POST -d '{"queries":["x"],"k":1}' "$RETRIEVER_URL"; do sleep 5; done
fi
echo "retriever up"

stage multi_data_a gpu src/rft_sample.py --model "$START" --out runs/rft_multi_a --n "$N_RFT" --k 8 \
  --min-calls 2 --sample-system multi
kept=$(wc -l < runs/rft_multi_a/rft.jsonl)
if [ "$kept" -lt "$MIN_KEEP" ]; then
  stage multi_data_b gpu src/rft_sample.py --model "$START" --out runs/rft_multi_b --skip $((N_RFT + N_RATES)) --n "$N_RFT" \
    --k 8 --min-calls 2 --sample-system multi --seed 321
fi
mkdir -p runs/rft_multi_data
cat runs/rft_multi_a/rft.jsonl $( [ -e runs/rft_multi_b/rft.jsonl ] && echo runs/rft_multi_b/rft.jsonl ) > runs/rft_multi_data/rft.jsonl
echo "multi-search RFT episodes: $(wc -l < runs/rft_multi_data/rft.jsonl)"

for s in $SEEDS; do
  stage rft_multi_s$s gpu src/train_sft.py --model "$START" --data runs/rft_multi_data/rft.jsonl --out runs/rft_multi_s$s --seed $s
  stage eval_rft_multi_s$s gpu src/eval.py --model runs/rft_multi_s$s/merged --name rft_multi_s$s --n "$EVAL_N"
  stage rates_rft_multi_s$s gpu src/rft_sample.py --model runs/rft_multi_s$s/merged --out runs/rates_rft_multi_s$s --skip "$N_RFT" --n "$N_RATES" --k 8 --no-sft --seed $((123 + s))
  stage rft_multi_grpo_s$s gpu src/train_grpo.py --run rft_multi_grpo_s$s --model runs/rft_multi_s$s/merged --filter runs/rates_rft_multi_s$s/pass_rates.jsonl --steps "$STEPS" --seed $s
  stage eval_rft_multi_grpo_s$s gpu src/eval.py --model runs/rft_multi_grpo_s$s/merged --name rft_multi_grpo_s$s --n "$EVAL_N"
done

arm() { local p=$1 out=""; for s in $SEEDS; do out="$out,${p}_s$s"; done; echo "${out#,}"; }
"$RETR_PY" src/stats.py --arms "start=start;rag=rag;grpo=$(arm grpo);rft=$(arm rft);rft_grpo=$(arm rft_grpo);rft_multi=$(arm rft_multi);rft_multi_grpo=$(arm rft_multi_grpo)" \
  --pairs "rft_multi_grpo:rft_grpo,rft_multi:rft,rft_multi_grpo:rft_multi,rft_multi_grpo:rag,rft_grpo:rft,rft_grpo:grpo,rft_grpo:rag" --out results/RESULTS_multi.md
echo "done $(date -Is)"
