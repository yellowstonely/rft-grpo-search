# RFT then GRPO for a Wikipedia search agent

**Status: experiment running. No results yet.** This README states the question, the setup and what will count as an answer before the numbers exist. The results section is filled in from `results/RESULTS.md` when the runs finish, whatever they show.

## Question

Does GRPO add anything for a small search agent once it has been fine-tuned on its own correct episodes, and does it need that fine-tuning to work at all?

Three arms, the same model, the same retriever and the same GRPO recipe:

| Arm | What it is |
|---|---|
| **GRPO** | GRPO starting from Qwen3-1.7B. |
| **RFT** | Rejection-sampling fine-tuning: sample 8 episodes per training question from Qwen3-1.7B, keep the correct ones that searched, and fine-tune on them (LoRA). |
| **RFT then GRPO** | GRPO starting from the RFT model. |

Each arm runs with 3 seeds. Seed *s* of RFT then GRPO starts from seed *s* of RFT, so those two are paired.

Baselines on the same questions: Qwen3-1.7B answering directly (no search), Qwen3-1.7B with RAG (the top 3 passages for the question, retrieved once), and Qwen3-1.7B as an agent with no training.

## Why

In an earlier experiment on a synthetic company wiki, RFT then GRPO beat RFT alone (35.7 to 42.3 exact match, second seed 41.3). The same GRPO from the untuned model reached only 15.3. The task was our own, so no one else could compare against it. This repo repeats the comparison on public benchmarks with published numbers.

## Setup (matches Search-R1 where it can)

- **Corpus and retriever:** the 2018 Wikipedia dump (21M passages of 100 words) and E5-base-v2, top 3 passages per search, as in [Search-R1](https://arxiv.org/abs/2503.09516).
- **Training questions:** NQ train + HotpotQA train, merged, as in Search-R1.
- **Benchmarks:** NQ (test), HotpotQA (dev), 2WikiMultiHopQA (dev), MuSiQue (dev), Bamboogle (test). NQ and HotpotQA are in-domain; the other three are not. The copies are FlashRAG's.
- **Metric:** exact match after SQuAD normalisation, against any gold answer.
- **Agent:** Qwen3-1.7B, thinking off, the model's own tool-call format, one tool (`search`), at most 4 searches, 3,072 tokens for the whole episode (model text and search results).
- **GRPO recipe** (carried over unchanged from the earlier experiment, where only the starting point mattered in ablations): LoRA rank 32 on all linear layers, learning rate 5e-6, KL penalty to the start model 0.01, 4 questions × 16 episodes per step, 0/1 exact-match reward, up to 120 steps, stop early once more than 90% of groups are all right or all wrong for 5 steps running.
- **GRPO questions:** fresh training questions (never used for RFT) that the starting model gets right in some but not all of 8 tries.
- **RFT data:** 6,000 training questions × 8 episodes from Qwen3-1.7B, at most 2 distinct correct episodes per question; 2 epochs, learning rate 1e-4, LoRA rank 32. The three RFT seeds share the data and differ in data order and LoRA initialisation.

### Where this differs from Search-R1

| | Search-R1 | This repo |
|---|---|---|
| Model | Qwen2.5-3B / 7B (base and instruct) | Qwen3-1.7B |
| Training | full fine-tuning, PPO or GRPO, ~1,000 steps | LoRA, GRPO, ≤120 steps |
| Index | flat E5 index (64.6 GB) | the same vectors, compressed to IVF-PQ (2.3 GB), top 50 candidates re-scored exactly with float16 copies. On 500 NQ test questions the top 3 match the flat index's top 3 for 97.3% of passages, and the top 1 matches for 97.8% (nprobe 512, efSearch 1024, 3.3 ms per query on CPU) |
| Tool format | `<search>` tags | Qwen3's native tool calls |
| Eval size | full test/dev sets | a fixed random 1,000 questions per benchmark (all 125 of Bamboogle), the same for every model |
| Hardware | 8 × H100 | one 16 GB laptop RTX 4090 |

So the published numbers are context, not a like-for-like comparison. The comparison this repo makes is between its own arms.

### Published reference points (exact match, from Search-R1 Table 2)

| Model | NQ | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|
| Qwen2.5-3B RAG | 34.8 | 25.5 | 22.6 | 4.7 | 8.0 |
| Qwen2.5-3B rejection sampling | 29.4 | 24.0 | 23.3 | 5.9 | 21.0 |
| Qwen2.5-3B Search-R1 (instruct) | 34.1 | 32.4 | 31.9 | 10.3 | 26.4 |
| Qwen2.5-7B Search-R1 (base) | 48.0 | 43.3 | 38.2 | 19.6 | 43.2 |

## What counts as an answer

- **RFT then GRPO helps** if its mean exact match over the five benchmarks beats RFT alone with a 95% paired bootstrap interval above zero, and the per-seed McNemar tests agree in direction for all three seeds.
- **RFT is needed** if RFT then GRPO beats GRPO from the start model in the same way.
- Differences inside the seed-to-seed spread are reported as ties.

## Results

Pending.

## Reproduce

```bash
TRAIN_PY=~/venvs/grpo/bin/python bash scripts/setup.sh      # a CPU venv for the retriever; checks the training venv
TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/smoke.sh     # small end-to-end check
TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/run_all.sh   # everything, resumable
python3 -m pytest -q tests                                  # CPU tests, no downloads
```

Disk: about 45 GB (corpus 5-6 GB, compressed index about 2 GB, float16 vectors 32 GB, models). RAM: the retriever needs about 4 GB. The flat index is streamed from Hugging Face once and never stored.

## Files

| File | What it does |
|---|---|
| `src/data.py` | downloads the question sets and writes `data/train.jsonl`, `data/eval/*.jsonl` |
| `src/build_corpus.py` | streams wiki-18 into compressed blocks |
| `src/build_index.py` | streams the flat E5 index into IVF-PQ plus float16 vectors, and measures agreement with exact search |
| `src/retriever.py` | E5 query encoder + index + corpus behind a small HTTP server |
| `src/env.py` | the `search` tool, as a TRL environment |
| `src/agent_loop.py` | multi-turn episodes outside the trainer, built token for token the way TRL's GRPOTrainer builds them |
| `src/rft_sample.py` | rejection sampling and pass rates |
| `src/train_sft.py`, `src/train_grpo.py` | RFT and GRPO (TRL 1.19, LoRA, vLLM colocated) |
| `src/eval.py`, `src/baselines.py` | exact match per benchmark; per-question outcomes for paired tests |
| `src/stats.py`, `src/paired.py` | results table, paired bootstrap and McNemar tests |

## License

MIT.
