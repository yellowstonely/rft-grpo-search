#!/usr/bin/env bash
# Extra arm: sequence-level distillation from a larger Qwen3 teacher, then GRPO (3 seeds), same recipe as run_all.sh.
# The teacher answers the training questions under the multi-search prompt; its correct episodes with >= 2 searches
# are saved under the plain prompt and Qwen3-1.7B is fine-tuned on them. A 500-question check runs first: the arm
# stops unless the teacher is more accurate than the student and its multi-search episodes are not less accurate
# than its single-search ones.
#   TEACHER=Qwen/Qwen3-8B-FP8 TRAIN_PY=... RETR_PY=... bash scripts/run_teacher.sh   (SKIP_GATE=1 runs past a failed gate)
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_PY=${TRAIN_PY:-python3}; RETR_PY=${RETR_PY:-python3}
SEEDS=${SEEDS:-"1 2 3"}
START=${START:-Qwen/Qwen3-1.7B}
TEACHER=${TEACHER:-Qwen/Qwen3-8B-FP8}
TMEM=${TMEM:-0.88}           # vLLM memory share for the teacher
N_RFT=${N_RFT:-6000}; N_RATES=${N_RATES:-2000}; STEPS=${STEPS:-120}; EVAL_N=${EVAL_N:-1000}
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

# gate: 500 fresh questions from the RFT range's end, multi-search prompt, 4 samples each
stage teacher_check gpu src/rft_sample.py --model "$TEACHER" --out runs/teacher_check --skip 14000 --n 500 --k 4 \
  --sample-system multi --no-sft --mem "$TMEM"
"$RETR_PY" - <<'PY'
import json, sys
t = json.load(open("runs/teacher_check/summary.json"))
s = json.load(open("runs/rft_multi_a/summary.json"))  # the student under the same prompt
def acc(d):
    """Overall sampled accuracy from the per-search-count breakdown."""
    e, a = d["episodes_by_searches"], d["accuracy_by_searches"]
    return sum(e[k] * a[k] for k in e) / sum(e.values())
ta, sa = acc(t), acc(s)
a = t["accuracy_by_searches"]; e = t["episodes_by_searches"]
multi = sum(e[k] * a[k] for k in e if int(k) >= 2) / max(1, sum(e[k] for k in e if int(k) >= 2))
one = a.get("1", 0.0)
print(f"teacher accuracy {ta:.3f} vs student {sa:.3f}; teacher 1 search {one:.3f}, 2+ searches {multi:.3f}; "
      f"share of 2+ search episodes {sum(e[k] for k in e if int(k) >= 2) / sum(e.values()):.2f}")
import os
if not (ta > sa + 0.03 and multi >= one):
    if os.environ.get("SKIP_GATE") == "1":  # run past the gate (decided after seeing the check; README says so)
        print("GATE FAILED, overridden with SKIP_GATE=1")
    else:
        print("GATE FAILED: stopping the teacher arm"); sys.exit(3)
else:
    print("gate passed")
PY

stage teacher_data gpu src/rft_sample.py --model "$TEACHER" --out runs/teacher_data --n "$N_RFT" --k 4 \
  --min-calls 2 --sample-system multi --mem "$TMEM"
for s in $SEEDS; do
  stage kd_s$s gpu src/train_sft.py --model "$START" --data runs/teacher_data/rft.jsonl --out runs/kd_s$s --seed $s
  stage eval_kd_s$s gpu src/eval.py --model runs/kd_s$s/merged --name kd_s$s --n "$EVAL_N"
  stage rates_kd_s$s gpu src/rft_sample.py --model runs/kd_s$s/merged --out runs/rates_kd_s$s --skip "$N_RFT" --n "$N_RATES" --k 8 --no-sft --seed $((123 + s))
  stage kd_grpo_s$s gpu src/train_grpo.py --run kd_grpo_s$s --model runs/kd_s$s/merged --filter runs/rates_kd_s$s/pass_rates.jsonl --steps "$STEPS" --seed $s
  stage eval_kd_grpo_s$s gpu src/eval.py --model runs/kd_grpo_s$s/merged --name kd_grpo_s$s --n "$EVAL_N"
done
stage eval_teacher gpu src/eval.py --model "$TEACHER" --name teacher --n "$EVAL_N" --mem "$TMEM"   # reference: the teacher itself, plain prompt
arm() { local p=$1 out=""; for s in $SEEDS; do out="$out,${p}_s$s"; done; echo "${out#,}"; }
"$RETR_PY" src/stats.py --arms "start=start;rag=rag;teacher=teacher;rft=$(arm rft);rft_grpo=$(arm rft_grpo);kd=$(arm kd);kd_grpo=$(arm kd_grpo)" \
  --pairs "kd_grpo:rft_grpo,kd:rft,kd_grpo:kd,kd_grpo:rag,kd_grpo:teacher" --out results/RESULTS_teacher.md
echo "done $(date -Is)"
