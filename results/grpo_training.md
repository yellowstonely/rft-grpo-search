## GRPO training diagnostics

Means of the first 10 and last 10 rollout steps (of 120; no run stopped early). "Zero-signal groups" is TRL's
`frac_reward_zero_std`: the share of 16-episode groups where every episode got the same reward. KL is the mean of the
first 20 and last 20 logged rows, with the largest single value.

| run | correct | searches | zero-signal groups | KL (max) |
|---|---|---|---|---|
| rft_grpo_s1 | 0.597 → 0.595 | 1.019 → 1.012 | 0.075 → 0.45 | 0.001 → 0.095 (1.68) |
| rft_grpo_s2 | 0.572 → 0.692 | 0.988 → 1.002 | 0.175 → 0.475 | 0.001 → 0.141 (5.30) |
| rft_grpo_s3 | 0.498 → 0.720 | 1.000 → 1.023 | 0.175 → 0.475 | 0.001 → 0.083 (1.45) |
| grpo_s1 | 0.577 → 0.719 | 1.000 → 1.009 | 0.225 → 0.45 | 0.007 → 0.066 (6.45) |
| grpo_s2 | 0.505 → 0.800 | 1.030 → 1.012 | 0.325 → 0.675 | 0.018 → 0.248 (1.75) |
| grpo_s3 | 0.705 → 0.780 | 0.986 → 1.023 | 0.225 → 0.725 | 0.011 → 1.042 (19.38) |

grpo_s3's last-20 KL comes from one spike (19.38 at row 226 of 240); the final rows are back at 0.02-0.15.

Pool sizes (fresh questions with 0 < pass rate < 1 out of 8 samples, from 2,000): 405 for the start model,
451 for RFT seed 1. 120 steps × 4 questions = 480 prompts, so each pool was seen about once.

## Index agreement with exact search (500 NQ test questions, top 50 IVF-PQ candidates re-scored exactly)

| nprobe | HNSW efSearch | top-3 overlap | top-1 same | ms/query (CPU) |
|---|---|---|---|---|
| 128 | 16 | 0.875 | 0.882 | 1.06 |
| 128 | 256 | 0.930 | 0.938 | 1.24 |
| 256 | 512 | 0.951 | 0.956 | 2.22 |
| **512** | **1024** | **0.973** | **0.978** | **3.27** (used) |

Without re-scoring (nprobe 128, top 3 straight from IVF-PQ): 0.628 overlap.
