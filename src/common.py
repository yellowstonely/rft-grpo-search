"""Shared helpers: load a model as a sampling backend, read question files, score episodes."""
import json  # files
import random  # subsets

import reward as R  # exact match
from agent_loop import HFBackend, Renderer, VLLMBackend  # generation backends
from env import make_prompt  # chat messages for a question

EVAL_SETS = ["nq", "hotpotqa", "2wiki", "musique", "bamboogle"]  # in-domain: nq, hotpotqa; the rest out of domain


def load(model, backend="vllm", cpu=False, max_len=8192, mem=0.6):
    """(backend, renderer) for a model folder or hub name. backend: "hf" or "vllm"."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # loading
    import torch  # device
    tok = AutoTokenizer.from_pretrained(model)  # tokenizer with the chat template
    tok.padding_side = "left"  # batched generation
    if backend == "vllm":
        return VLLMBackend(model, mem=mem, max_len=max_len), Renderer(tok)
    dev = "cpu" if cpu else "cuda"
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32 if cpu else torch.bfloat16).to(dev).eval()
    return HFBackend(m, tok), Renderer(tok)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)]


def with_prompt(rows):
    """Add the chat prompt to question rows {"id", "question", "golden_answers", ...}."""
    return [dict(r, prompt=make_prompt(r["question"])) for r in rows]


def eval_questions(name, n, seed=0, folder="data/eval"):
    """A fixed random subset of n questions of one benchmark (all of it if smaller): the same for every model."""
    rows = read_jsonl(f"{folder}/{name}.jsonl")
    if n and n < len(rows):
        rows = random.Random(seed).sample(rows, n)
    return with_prompt(rows)


def score(ep):
    """Outcome fields of one finished episode (from agent_loop.run_episodes)."""
    final = R.final_text(ep["messages"])  # final answer turn, or None
    pred = R.extract_answer(final)  # the answer
    return dict(correct=R.exact_match(pred, ep["row"]["golden_answers"]), pred=pred, answered=pred is not None,
                cut=ep["truncated"], calls=len(ep["queries"]), hit=ep["hit"], result_words=ep["result_words"],
                model_tokens=sum(ep["tool_mask"]), tokens=len(ep["completion_ids"]))
