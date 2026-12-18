"""Two no-training baselines in the same format as eval.py: direct answer (no search) and RAG (the top 3
passages for the question itself, retrieved once, put in the prompt). Without tools, Qwen3-1.7B usually ignores
the <answer> format and answers bare, so a reply without the tag is scored on its first line (generous to the
baselines; the agent arms get no such fallback).

    flock /tmp/gpu.lock python3 src/baselines.py --model Qwen/Qwen3-1.7B
"""
import argparse  # flags
import json  # output
import os  # folders

from common import EVAL_SETS, eval_questions  # questions
from reward import exact_match, extract_answer  # scoring
from retriever import Client, format_passages  # retrieval

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-1.7B")
p.add_argument("--sets", default=",".join(EVAL_SETS))
p.add_argument("--n", type=int, default=1000)
args = p.parse_args()

from transformers import AutoTokenizer  # chat template
from vllm import LLM, SamplingParams  # generation

tok = AutoTokenizer.from_pretrained(args.model)
llm = LLM(model=args.model, gpu_memory_utilization=0.6, max_model_len=4096, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=256)
INSTR = ("Answer the question. Reply with only the answer inside <answer> and </answer>, for example "
         "<answer> Beijing </answer>. The answer should be short: a name, a date, a number or a short phrase.")
client = Client()
for mode in ("direct", "rag"):
    row = {"name": mode, "model": args.model, "n": args.n}
    os.makedirs(f"results/episodes/{mode}", exist_ok=True)
    for name in args.sets.split(","):
        qs = eval_questions(name, args.n)
        ctx = [""] * len(qs)
        if mode == "rag":
            docs = client.search([q["question"] for q in qs], 3)
            ctx = [f"Wikipedia passages:\n{format_passages(d)}\n\n" for d in docs]
        prompts = [tok.apply_chat_template([{"role": "system", "content": INSTR},
                                            {"role": "user", "content": c + "Question: " + q["question"]}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for q, c in zip(qs, ctx)]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        S = []
        with open(f"results/episodes/{mode}/{name}.jsonl", "w") as fh:
            for q, o in zip(qs, outs):
                text = o.outputs[0].text
                pred = extract_answer(text)  # the tag, if it wrote one
                if pred is None and text.strip():  # without tools Qwen3 often answers bare ("Albert Einstein"):
                    pred = text.strip().splitlines()[0].strip()  # take its first line, so the baseline is not scored on format
                s = {"id": q["id"], "correct": exact_match(pred, q["golden_answers"]), "pred": pred, "tagged": "<answer>" in text.lower(), "output": text}
                S.append(s)
                fh.write(json.dumps(s) + "\n")
        row[f"em_{name}"] = round(100 * sum(s["correct"] for s in S) / len(S), 1)
        print(mode, name, row[f"em_{name}"], flush=True)
    sets = args.sets.split(",")
    row["em_avg"] = round(sum(row[f"em_{s}"] for s in sets) / len(sets), 1)
    with open("results/evals.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
