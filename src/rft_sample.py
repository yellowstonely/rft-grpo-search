"""Rejection sampling: sample k episodes per training question, keep the correct ones as SFT data, and record each
question's pass rate (train_grpo.py --filter keeps the questions with 0 < pass rate < 1).

    python3 src/rft_sample.py --model Qwen/Qwen3-1.7B --out runs/rft_data --n 6000 --k 8
    python3 src/rft_sample.py --model runs/rft_s1/merged --out runs/rates_rft_s1 --skip 6000 --n 3000 --k 8 --no-sft
Questions are the first n of data/train.jsonl after skipping `skip`. RFT data uses questions [0, 6000); GRPO
filters use fresh questions [6000, 9000), never seen in RFT (the agentic RL hands-on found this matters).
"""
import argparse  # flags
import json  # files
import os  # folders
from collections import Counter  # histogram

from agent_loop import run_episodes  # same episode loop as training
from common import load, read_jsonl, score, with_prompt  # helpers
from env import SYSTEM, SYSTEM_MULTI, make_prompt, tool_schemas  # prompts; the "tools" column for SFT

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=6000)  # questions
p.add_argument("--skip", type=int, default=0)  # skip the first questions of data/train.jsonl
p.add_argument("--k", type=int, default=8)  # episodes per question
p.add_argument("--keep", type=int, default=2)  # at most this many distinct correct episodes per question
p.add_argument("--budget", type=int, default=3072)  # max_completion_length (as in GRPO)
p.add_argument("--max-calls", type=int, default=4)
p.add_argument("--require-search", action="store_true")  # SFT data: keep only correct episodes that searched
p.add_argument("--min-calls", type=int, default=0)  # SFT data: keep only correct episodes with at least this many searches
p.add_argument("--sample-system", default="plain", choices=["plain", "multi"])  # system prompt while sampling; SFT rows always get the plain one
p.add_argument("--no-sft", action="store_true")  # pass rates only
p.add_argument("--backend", default="vllm")
p.add_argument("--mem", type=float, default=0.6)  # vLLM GPU memory share (a larger teacher needs ~0.9)
p.add_argument("--cpu", action="store_true")
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
be, rd = load(args.model, args.backend, args.cpu, max_len=args.budget + 1024, mem=args.mem)
qs = with_prompt(read_jsonl("data/train.jsonl")[args.skip:args.skip + args.n])
if args.sample_system == "multi":
    for q in qs:
        q["sft_prompt"] = q["prompt"]  # what the SFT rows will show (plain prompt)
        q["prompt"] = make_prompt(q["question"], SYSTEM_MULTI)  # what sampling uses
eps = run_episodes([q for q in qs for _ in range(args.k)], be, rd, max_completion_length=args.budget, temperature=1.0,
                   max_calls=args.max_calls, seed=args.seed)  # k episodes per question
schemas = tool_schemas()
kept, hist, by_src, calls_hist, calls_correct = 0, Counter(), {}, Counter(), Counter()
f_sft = None if args.no_sft else open(f"{args.out}/rft.jsonl", "w")
with open(f"{args.out}/pass_rates.jsonl", "w") as f_pr:
    for i, q in enumerate(qs):
        group = eps[i * args.k:(i + 1) * args.k]  # this question's episodes
        S = [score(e) for e in group]
        right = int(sum(s["correct"] for s in S))
        for s_ in S:
            calls_hist[min(s_["calls"], 5)] += 1  # searches per episode (5 = 5 or more)
            calls_correct[min(s_["calls"], 5)] += s_["correct"]
        hist[right] += 1
        by_src.setdefault(q["source"], []).append(right / args.k)
        f_pr.write(json.dumps({"id": q["id"], "source": q["source"], "pass_rate": right / args.k}) + "\n")
        if f_sft is None:
            continue
        seen = set()  # distinct correct episodes (by their tokens)
        for e, s in zip(group, S):
            sig = tuple(e["completion_ids"])
            ok_calls = s["calls"] >= max(args.min_calls, 1 if args.require_search else 0)  # enough searches
            if s["correct"] and ok_calls and sig not in seen and len(seen) < args.keep:
                seen.add(sig)
                prompt = q.get("sft_prompt", q["prompt"])  # always the plain prompt in SFT data
                f_sft.write(json.dumps({"id": q["id"], "messages": prompt + e["messages"], "tools": schemas,
                                        "searches": s["calls"]}) + "\n")
        kept += len(seen)
n = len(qs)
summary = {"episodes": len(eps), "kept": kept, "questions_with_a_correct_episode": n - hist[0],
           "pass_rate_by_source": {k: round(sum(v) / len(v), 3) for k, v in by_src.items()},
           "questions_by_number_right": dict(sorted(hist.items())),
           "no_signal_pct": round(100 * (hist[0] + hist[args.k]) / n, 1),
           "mixed_questions": n - hist[0] - hist[args.k],
           "episodes_by_searches": {str(k): v for k, v in sorted(calls_hist.items())},  # 5 = 5 or more
           "accuracy_by_searches": {str(k): round(calls_correct[k] / v, 3) for k, v in sorted(calls_hist.items())},
           "sample_system": args.sample_system, "min_calls": args.min_calls}
json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
