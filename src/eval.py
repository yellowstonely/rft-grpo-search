"""Exact match of an agent on the benchmarks, greedy, plus the numbers that explain it.

    flock /tmp/gpu.lock python3 src/eval.py --model runs/rft_s1/merged --name rft_s1
Every model sees the same fixed subset of each benchmark (--n per set, seed 0; Bamboogle has 125 and is used whole).
Per-question outcomes go to results/episodes/<name>/<set>.jsonl, so stats.py can run paired tests between arms;
one summary row per run is appended to results/evals.jsonl.
"""
import argparse  # flags
import json  # output
import os  # folders
import time  # timing

from agent_loop import run_episodes  # the episode loop (same as training)
from common import EVAL_SETS, eval_questions, load, score  # helpers

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)  # folder or hub name
p.add_argument("--name", required=True)  # label
p.add_argument("--sets", default=",".join(EVAL_SETS))
p.add_argument("--n", type=int, default=1000)  # questions per benchmark (0 = all)
p.add_argument("--budget", type=int, default=3072)  # max_completion_length, as in training
p.add_argument("--max-calls", type=int, default=4)
p.add_argument("--backend", default="vllm")
p.add_argument("--mem", type=float, default=0.6)  # vLLM GPU memory share
p.add_argument("--cpu", action="store_true")
args = p.parse_args()

be, rd = load(args.model, args.backend, args.cpu, max_len=args.budget + 1024, mem=args.mem)
row = {"name": args.name, "model": args.model, "n": args.n, "budget": args.budget, "max_calls": args.max_calls}
os.makedirs(f"results/episodes/{args.name}", exist_ok=True)
t = time.time()
for name in args.sets.split(","):
    qs = eval_questions(name, args.n)
    eps = run_episodes(qs, be, rd, max_completion_length=args.budget, temperature=0.0, max_calls=args.max_calls)
    S = [score(e) for e in eps]
    row[f"em_{name}"] = round(100 * sum(s["correct"] for s in S) / len(S), 1)
    row[f"searches_{name}"] = round(sum(s["calls"] for s in S) / len(S), 2)
    row[f"hit_{name}"] = round(100 * sum(s["hit"] for s in S) / len(S), 1)  # a gold answer was in some passage
    row[f"no_answer_{name}"] = round(100 * sum(not s["answered"] for s in S) / len(S), 1)
    row[f"tokens_{name}"] = round(sum(s["tokens"] for s in S) / len(S), 1)
    with open(f"results/episodes/{args.name}/{name}.jsonl", "w") as fh:
        for e, s in zip(eps, S):
            fh.write(json.dumps({"id": e["row"]["id"], "golden_answers": e["row"]["golden_answers"], **s,
                                 "queries": e["queries"], "messages": e["messages"]}) + "\n")
    print(name, {k: v for k, v in row.items() if k.endswith(name)}, flush=True)
sets = args.sets.split(",")
row["em_avg"] = round(sum(row[f"em_{s}"] for s in sets) / len(sets), 1)  # unweighted mean over benchmarks
row["seconds"] = round(time.time() - t, 1)
print(json.dumps(row, indent=1))
os.makedirs("results", exist_ok=True)
with open("results/evals.jsonl", "a") as fh:
    fh.write(json.dumps(row) + "\n")
