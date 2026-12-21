# RFT then GRPO for a Wikipedia search agent

**Result (3 seeds, Qwen3-1.7B, LoRA, one 16 GB laptop GPU):** RFT then GRPO beats RFT alone by **+1.9** exact-match points (95% CI +1.2 to +2.6) and GRPO from the untuned model by **+2.9** (+2.3 to +3.5), averaged over NQ, HotpotQA, 2WikiMultiHopQA, MuSiQue and Bamboogle. Both differences hold in every seed. But that agent only **ties plain RAG** (+0.1, CI −1.2 to +1.3), and it never learned to search more than once per question.

**Follow-up arm, multi-search RFT then GRPO:** RFT data restricted to correct episodes with 2+ searches teaches the model to search about twice per question. GRPO on top reaches **19.0 ± 0.1**, the best arm, but its lead over the first RFT then GRPO (+0.6, CI −0.2 to +1.4) and over RAG (+0.7, CI −0.6 to +2.0) is not significant. It trades single-hop NQ (−1.6) for 2Wiki (+2.1) and MuSiQue (+1.1).

The question, the arms and the pass rule below were written before the runs; the results section was added after them, unchanged in its criteria.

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

Exact match (%), 1,000 fixed questions per benchmark (Bamboogle: all 125), greedy decoding. Trained arms: mean ± standard deviation over 3 seeds.

| | NQ | HotpotQA | 2Wiki | MuSiQue | Bamboogle | **avg** |
|---|---|---|---|---|---|---|
| No search (direct answer) | 8.5 | 7.8 | 19.2 | 1.4 | 2.4 | 7.9 |
| RAG (top 3 for the question, once) | 34.6 | 23.9 | 21.7 | 3.4 | 8.0 | 18.3 |
| Search agent, no training | 29.7 | 15.4 | 8.9 | 2.0 | 6.4 | 12.5 |
| GRPO | 33.8 ± 0.6 | 20.3 ± 0.6 | 13.7 ± 0.2 | 3.3 ± 0.4 | 6.7 ± 0.9 | 15.5 ± 0.5 |
| RFT | 34.4 ± 0.2 | 21.1 ± 0.4 | 17.9 ± 0.9 | 3.1 ± 0.2 | 6.1 ± 0.5 | 16.5 ± 0.4 |
| **RFT then GRPO** | **36.5 ± 0.4** | **24.7 ± 0.4** | **20.1 ± 1.6** | **3.6 ± 0.0** | **7.2 ± 0.8** | **18.4 ± 0.3** |

Average per seed (seeds 1 / 2 / 3): RFT then GRPO 18.4 / 18.8 / 18.1; RFT 16.1 / 16.9 / 16.6; GRPO 15.1 / 16.0 / 15.5.

### Against the pre-registered rule

| Claim | Paired difference (avg EM) | 95% bootstrap CI | Per seed | Verdict |
|---|---|---|---|---|
| RFT then GRPO helps over RFT | +1.9 | [+1.2, +2.6] | +2.3, +1.9, +1.5 | **holds** |
| RFT is needed (RFT then GRPO over GRPO) | +2.9 | [+2.3, +3.5] | +3.3, +2.8, +2.6 | **holds** |
| RFT then GRPO over plain RAG | +0.1 | [−1.2, +1.3] | | **tie** |

Per benchmark, the gains over RFT are clear on NQ (+2.2), HotpotQA (+3.6) and 2Wiki (+2.2); on MuSiQue (+0.5) and Bamboogle (+1.1, 125 questions) they are inside the noise. Per-seed McNemar tests and every other pair are in [`results/RESULTS.md`](results/RESULTS.md).

### What the agents actually learned

- **The answer format, first.** The untrained agent ends 2-21% of episodes without an answer (it runs out of budget or never closes `<answer>`). RFT and GRPO both bring that to about 0. This is most of RFT's +4.0 over the untrained agent.
- **Better single queries.** GRPO raised how often a gold answer appears in the retrieved passages (NQ 62% → 67-68%, HotpotQA 34% → 37-38% from RFT).
- **Not multi-hop search.** Every arm searches 1.00-1.18 times per question on every benchmark, the untrained one included. With one search, multi-hop questions (MuSiQue, Bamboogle, much of 2Wiki) stay near the floor. That is why the best agent only matches retrieve-once RAG.
- **GRPO from the untuned model trains on the same signal but transfers less.** Its training reward rose more (0.51-0.71 → 0.72-0.80) than RFT then GRPO's, yet it scored 2.9 points lower on the benchmarks, most of it on 2Wiki (−6.4).
- **The pass-rate pools ran dry.** By the last steps, 45-73% of 16-episode groups were all right or all wrong (from 8-33% at the start). See [`results/grpo_training.md`](results/grpo_training.md).

### Limits

- One model (Qwen3-1.7B), LoRA rank 32, 120 GRPO steps. Search-R1 trains full models for about 1,000 steps; longer or larger runs may change the gaps.
- The comparison with RAG is not apples to apples in its favour or ours: RAG replies were scored on their first line when the `<answer>` tag was missing (Qwen3 answers bare without tools; over 99% of RAG replies had no tag), while the agent arms get no such fallback.
- The three RFT seeds share one set of sampled episodes; seeds vary data order and LoRA initialisation only.
- Evaluation uses fixed 1,000-question subsets, not the full dev/test sets.
- The index is a compressed copy of Search-R1's: its top 3 agree with the flat index on 97.3% of passages (measured on 500 NQ questions).
- Against Search-R1's Qwen2.5-3B instruct model (34.1 / 32.4 / 31.9 / 10.3 / 26.4), our 1.7B agent is ahead on NQ and well behind on the multi-hop sets, again because it never searches twice.

## Follow-up: teaching a second search

The three arms above never search twice. This arm tests whether RFT data that contains second searches fixes that.

- **Data.** Qwen3-1.7B answers 12,000 training questions (the 6,000 RFT questions plus 6,000 fresh ones) 8 times each under a system prompt that asks for several searches (`SYSTEM_MULTI` in `src/env.py`). Correct episodes with 2 or more searches are kept (at most 2 per question; 2,545 episodes) and saved under the **plain** prompt, so the fine-tuned model must search twice unprompted.
- **Training.** Same RFT and GRPO recipes and seeds as above (`scripts/run_multi.sh`).

| | NQ | HotpotQA | 2Wiki | MuSiQue | Bamboogle | **avg** | searches |
|---|---|---|---|---|---|---|---|
| RFT | 34.4 ± 0.2 | 21.1 ± 0.4 | 17.9 ± 0.9 | 3.1 ± 0.2 | 6.1 ± 0.5 | 16.5 ± 0.4 | 1.0-1.2 |
| RFT then GRPO | 36.5 ± 0.4 | 24.7 ± 0.4 | 20.1 ± 1.6 | 3.6 ± 0.0 | 7.2 ± 0.8 | 18.4 ± 0.3 | 1.0-1.1 |
| Multi-search RFT | 31.8 ± 0.2 | 21.3 ± 0.4 | 19.6 ± 0.6 | 3.5 ± 0.1 | 6.7 ± 0.9 | 16.6 ± 0.3 | 2.0-2.2 |
| **Multi-search RFT then GRPO** | 34.9 ± 0.3 | **24.8 ± 0.3** | **22.2 ± 0.7** | **4.7 ± 0.2** | **8.3 ± 0.5** | **19.0 ± 0.1** | 2.0-2.2 |

| Pair | avg diff | 95% CI |
|---|---|---|
| Multi-search RFT then GRPO vs multi-search RFT | +2.4 | [+1.8, +3.1] |
| Multi-search RFT then GRPO vs RFT then GRPO | +0.6 | [−0.2, +1.4] |
| Multi-search RFT vs RFT | +0.1 | [−0.8, +1.0] |
| Multi-search RFT then GRPO vs RAG | +0.7 | [−0.6, +2.0] |

What it shows:

- **The behaviour transfers.** The fine-tuned model searches 2.0-2.2 times per question without being asked, and the share of episodes whose passages contain a gold answer rises (HotpotQA 34% → 44%, 2Wiki 24% → 32%, after GRPO).
- **GRPO again adds about 2 points on top of RFT** (+2.4 here, +1.9 before), in every seed.
- **The second search pays on multi-hop sets and costs on NQ.** Against the first RFT then GRPO it gains on 2Wiki (+2.1, CI +0.1 to +4.2) and MuSiQue (+1.1, CI +0.2 to +2.0) and loses on single-hop NQ (−1.6, CI −3.4 to +0.1). Averaged, the difference is not significant.
- **The model does not yet use the second search well.** While sampling the data, episodes with 2 searches were not more accurate than episodes with 1 (0.21 vs 0.24). Twice the tokens per episode (about 1,050 vs 520) bought a small, uneven gain.
- **Cost:** about 4.5 GPU-hours per seed against 3.3, because episodes are twice as long.

### A stronger teacher (stopped at its gate)

A planned arm would fine-tune on correct multi-search episodes written by Qwen3-8B (`scripts/run_teacher.sh`). A 500-question check ran first: Qwen3-8B is far more accurate (43.1% vs 22.5% for the student under the same prompt), but its 2+ search episodes were less accurate than its 1-search ones (39.7% vs 50.1%). The gate required the opposite, so the arm stopped. That comparison is confounded (harder questions draw more searches), so it does not show that a second search hurts; it shows that this check cannot confirm the teacher's second searches help. Details in [`results/RESULTS_multi.md`](results/RESULTS_multi.md).

## Reproduce

```bash
TRAIN_PY=~/venvs/grpo/bin/python bash scripts/setup.sh      # a CPU venv for the retriever; checks the training venv
TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/smoke.sh     # small end-to-end check
TRAIN_PY=~/venvs/grpo/bin/python RETR_PY=~/venvs/retr/bin/python bash scripts/run_all.sh   # everything, resumable
python3 -m pytest -q tests                                  # CPU tests, no downloads
```

Disk: about 45 GB (corpus 5 GB, compressed index 2.3 GB, float16 vectors 32 GB, models), plus 66 GB if you download the raw corpus and flat index first instead of streaming them. RAM: the retriever needs about 4 GB.

Time on a laptop RTX 4090 (16 GB): index build about 50 min on CPU; one seed of all three arms about 3 h 20 min (RFT 33 min, each GRPO run about 70 min, each eval about 4-5 min); everything about 10.5 GPU-hours.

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
| `src/index_check.py` | index agreement with exact search over a grid of nprobe / efSearch / candidates |
| `results/` | `RESULTS.md` (tables and tests), `RESULTS_multi.md` (with the multi-search arm and the teacher check), `evals.jsonl` (every eval row), `grpo_training.md` (training diagnostics, index agreement) |
| `scripts/run_multi.sh`, `scripts/run_teacher.sh` | the multi-search arm; the teacher arm with its gate |

## License

MIT.
