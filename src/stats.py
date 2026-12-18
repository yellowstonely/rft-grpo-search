"""Results table and paired tests from results/episodes/<run>/<set>.jsonl.

    python3 src/stats.py --arms "start=start;grpo=grpo_s1,grpo_s2,grpo_s3;rft=rft_s1,rft_s2,rft_s3;rft_grpo=rft_grpo_s1,rft_grpo_s2,rft_grpo_s3" \
        --pairs "rft_grpo:rft,rft_grpo:grpo,rft:start,grpo:start" --out results/RESULTS.md
For each arm: mean and standard deviation over its seeds per benchmark. For each pair A:B:
  - the difference in mean EM (each question averaged over seeds), with a 95% paired bootstrap interval
    over questions (10,000 resamples), per benchmark and for the average over benchmarks;
  - per matched seed (seed s of A against seed s of B, e.g. RFT seed 1 and RFT->GRPO started from it): the
    exact McNemar test on the questions where exactly one of the two is right.
"""
import argparse  # flags
import json  # files
import os  # paths

import numpy as np  # bootstrap

EVAL_SETS = ["nq", "hotpotqa", "2wiki", "musique", "bamboogle"]  # as in common.py
from paired import bootstrap_means, mcnemar  # tests

p = argparse.ArgumentParser()
p.add_argument("--arms", required=True)  # name=run1,run2;name2=...
p.add_argument("--pairs", default="")  # A:B,...
p.add_argument("--sets", default=",".join(EVAL_SETS))
p.add_argument("--out", default="results/RESULTS.md")
p.add_argument("--boot", type=int, default=10_000)
a = p.parse_args()
sets = a.sets.split(",")
arms = {k: v.split(",") for k, v in (x.split("=") for x in a.arms.split(";"))}


def outcomes(run, s):
    """{question id: 0/1} for one run on one benchmark."""
    f = f"results/episodes/{run}/{s}.jsonl"
    return {json.loads(l)["id"]: float(json.loads(l)["correct"]) for l in open(f)} if os.path.exists(f) else None


data = {arm: {s: [o for o in (outcomes(r, s) for r in runs) if o is not None] for s in sets} for arm, runs in arms.items()}
lines = ["| Arm | seeds | " + " | ".join(sets) + " | avg |", "|---|---|" + "---|" * (len(sets) + 1)]
for arm, per in data.items():
    cells, avgs = [], []
    for s in sets:
        ems = [100 * np.mean(list(o.values())) for o in per[s]]  # EM per seed
        cells.append(f"{np.mean(ems):.1f} ± {np.std(ems, ddof=1):.1f}" if len(ems) > 1 else (f"{ems[0]:.1f}" if ems else "-"))
    for i in range(min(len(per[s]) for s in sets)):  # average over benchmarks, per seed
        avgs.append(np.mean([100 * np.mean(list(per[s][i].values())) for s in sets]))
    avg = f"{np.mean(avgs):.1f} ± {np.std(avgs, ddof=1):.1f}" if len(avgs) > 1 else (f"{avgs[0]:.1f}" if avgs else "-")
    lines.append(f"| {arm} | {len(per[sets[0]])} | " + " | ".join(cells) + f" | {avg} |")


rng = np.random.default_rng(0)
out = ["## Paired comparisons", ""]
for pair in [x for x in a.pairs.split(",") if x]:
    A, B = pair.split(":")
    out += [f"### {A} vs {B}", "", "| benchmark | diff (EM pts) | 95% CI | per-seed McNemar p (A wins / B wins) |", "|---|---|---|---|"]
    diffs_all = []
    for s in sets:
        ids = sorted(set.intersection(*[set(o) for o in data[A][s] + data[B][s]]))  # questions in every run
        ma = np.mean([[o[i] for i in ids] for o in data[A][s]], 0)  # per-question mean over seeds
        mb = np.mean([[o[i] for i in ids] for o in data[B][s]], 0)
        d = ma - mb
        bs = bootstrap_means(d, a.boot, rng)
        diffs_all.append((d, bs))
        tests = []
        for oa, ob in zip(data[A][s], data[B][s]):  # matched seeds
            pv, b, c = mcnemar(np.array([oa[i] for i in ids]), np.array([ob[i] for i in ids]))
            tests.append(f"{pv:.3f} ({b}/{c})")
        out.append(f"| {s} | {100 * d.mean():+.1f} | [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}] | {'; '.join(tests)} |")
    avg_bs = np.mean([np.array(bs) for _, bs in diffs_all], 0)  # average over benchmarks, resampled within each
    avg_d = np.mean([d.mean() for d, _ in diffs_all])
    out += [f"| **avg** | {100 * avg_d:+.1f} | [{100 * np.percentile(avg_bs, 2.5):+.1f}, {100 * np.percentile(avg_bs, 97.5):+.1f}] | |", ""]
text = "## Exact match (%), mean ± sd over seeds\n\n" + "\n".join(lines) + "\n\n" + "\n".join(out)
open(a.out, "w").write(text)
print(text)
