## Exact match (%), mean ± sd over seeds

| Arm | seeds | nq | hotpotqa | 2wiki | musique | bamboogle | avg |
|---|---|---|---|---|---|---|---|
| start | 1 | 29.7 | 15.4 | 8.9 | 2.0 | 6.4 | 12.5 |
| rag | 1 | 34.6 | 23.9 | 21.7 | 3.4 | 8.0 | 18.3 |
| grpo | 3 | 33.8 ± 0.6 | 20.3 ± 0.6 | 13.7 ± 0.2 | 3.3 ± 0.4 | 6.7 ± 0.9 | 15.5 ± 0.5 |
| rft | 3 | 34.4 ± 0.2 | 21.1 ± 0.4 | 17.9 ± 0.9 | 3.1 ± 0.2 | 6.1 ± 0.5 | 16.5 ± 0.4 |
| rft_grpo | 3 | 36.5 ± 0.4 | 24.7 ± 0.4 | 20.1 ± 1.6 | 3.6 ± 0.0 | 7.2 ± 0.8 | 18.4 ± 0.3 |
| rft_multi | 3 | 31.8 ± 0.2 | 21.3 ± 0.4 | 19.6 ± 0.6 | 3.5 ± 0.1 | 6.7 ± 0.9 | 16.6 ± 0.3 |
| rft_multi_grpo | 3 | 34.9 ± 0.3 | 24.8 ± 0.3 | 22.2 ± 0.7 | 4.7 ± 0.2 | 8.3 ± 0.5 | 19.0 ± 0.1 |

## Paired comparisons

### rft_multi_grpo vs rft_grpo

| benchmark | diff (EM pts) | 95% CI | per-seed McNemar p (A wins / B wins) |
|---|---|---|---|
| nq | -1.6 | [-3.4, +0.1] | 0.120 (51/69); 0.168 (59/76); 0.259 (50/63) |
| hotpotqa | +0.2 | [-1.5, +1.9] | 0.659 (67/61); 0.702 (52/57); 0.786 (63/59) |
| 2wiki | +2.1 | [+0.1, +4.2] | 0.061 (102/76); 0.505 (96/86); 0.039 (100/72) |
| musique | +1.1 | [+0.2, +2.0] | 0.136 (19/10); 0.061 (20/9); 0.058 (23/11) |
| bamboogle | +1.1 | [-0.8, +3.2] | 1.000 (2/1); 0.688 (4/2); 1.000 (3/2) |
| **avg** | +0.6 | [-0.2, +1.4] | |

### rft_multi vs rft

| benchmark | diff (EM pts) | 95% CI | per-seed McNemar p (A wins / B wins) |
|---|---|---|---|
| nq | -2.5 | [-4.4, -0.7] | 0.031 (45/69); 0.032 (55/81); 0.019 (44/70) |
| hotpotqa | +0.2 | [-1.8, +2.2] | 0.478 (68/59); 1.000 (62/61); 0.865 (68/71) |
| 2wiki | +1.7 | [-0.3, +3.8] | 0.019 (98/67); 0.753 (83/78); 0.270 (88/73) |
| musique | +0.4 | [-0.3, +1.2] | 0.167 (13/6); 0.664 (12/9); 0.690 (14/11) |
| bamboogle | +0.5 | [-2.1, +3.2] | 0.625 (3/1); 1.000 (1/2); 1.000 (3/2) |
| **avg** | +0.1 | [-0.8, +1.0] | |

### rft_multi_grpo vs rft_multi

| benchmark | diff (EM pts) | 95% CI | per-seed McNemar p (A wins / B wins) |
|---|---|---|---|
| nq | +3.1 | [+1.7, +4.5] | 0.001 (52/23); 0.002 (68/36); 0.000 (55/23) |
| hotpotqa | +3.5 | [+2.1, +4.9] | 0.000 (57/24); 0.002 (61/31); 0.000 (66/24) |
| 2wiki | +2.6 | [+1.4, +3.9] | 0.070 (59/40); 0.001 (71/35); 0.009 (51/27) |
| musique | +1.2 | [+0.4, +2.0] | 0.093 (16/7); 0.011 (18/5); 0.011 (18/5) |
| bamboogle | +1.6 | [-0.3, +3.7] | 0.625 (3/1); 0.250 (3/0); 1.000 (2/1) |
| **avg** | +2.4 | [+1.8, +3.1] | |

### rft_multi_grpo vs rag

| benchmark | diff (EM pts) | 95% CI | per-seed McNemar p (A wins / B wins) |
|---|---|---|---|
| nq | +0.3 | [-2.1, +2.8] | 1.000 (92/91) |
| hotpotqa | +0.9 | [-1.4, +3.3] | 0.482 (87/77) |
| 2wiki | +0.5 | [-2.3, +3.2] | 0.840 (113/109) |
| musique | +1.3 | [+0.2, +2.3] | 0.071 (21/10) |
| bamboogle | +0.3 | [-4.5, +5.1] | 1.000 (6/5) |
| **avg** | +0.7 | [-0.6, +2.0] | |

(The rft_grpo vs rft, rft_grpo vs grpo and rft_grpo vs rag tables are in RESULTS.md and reproduce here unchanged.)

## Sampling the multi-search RFT data (start model, multi-search prompt, 2 batches of 6,000 questions × 8)

Accuracy by number of searches, batch 1 (48,000 episodes): 1 search 0.240 (30,935 episodes), 2 searches 0.209 (14,235),
3 searches 0.206 (1,829), 4 searches 0.068 (635). Kept: 2,545 correct episodes with 2+ searches (at most 2 per question).

## Teacher check (Qwen3-8B-FP8, 500 fresh questions × 4, multi-search prompt): arm stopped at its gate

Accuracy 0.431 (student under the same prompt: 0.225). By searches: 1 search 0.501 (711 episodes), 2 searches 0.475 (648),
3 searches 0.373 (378), 4 searches 0.224 (241). The gate required 2+ search episodes to be at least as accurate as
1-search ones (0.397 vs 0.501), so the distillation arm did not run. This comparison is confounded: harder questions
draw more searches, so it cannot show that a second search hurts.
