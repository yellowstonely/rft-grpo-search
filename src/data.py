"""Download the question sets (FlashRAG's copies, the ones Search-R1 uses) and write data/train.jsonl, data/eval/*.jsonl.

    python3 src/data.py
Training = NQ train + HotpotQA train, as in Search-R1. Evaluation = NQ test, HotpotQA dev, 2WikiMultiHopQA dev,
MuSiQue dev, Bamboogle test (plus TriviaQA test and PopQA test, written but not in the default eval).
Rows: {"id", "question", "golden_answers": [...], "source"}.
"""
import json  # rows
import os  # folders
import random  # shuffle

from huggingface_hub import HfApi, hf_hub_download  # FlashRAG datasets

REPO = "RUC-NLPIR/FlashRAG_datasets"
EVAL = {"nq": ("nq", "test"), "hotpotqa": ("hotpotqa", "dev"), "2wiki": ("2wikimultihopqa", "dev"),
        "musique": ("musique", "dev"), "bamboogle": ("bamboogle", "test"), "triviaqa": ("triviaqa", "test"),
        "popqa": ("popqa", "test")}
TRAIN = [("nq", "train"), ("hotpotqa", "train")]
files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")]  # every file in the dataset repo


def load(folder, split):
    """Rows of one FlashRAG split (jsonl)."""
    name = next(f for f in files if f.startswith(f"{folder}/{split}") and f.endswith(".jsonl"))
    path = hf_hub_download(REPO, name, repo_type="dataset")
    out = []
    for l in open(path):
        r = json.loads(l)
        golds = [g for g in r["golden_answers"] if str(g).strip()]  # some rows carry empty strings
        if golds:
            out.append({"id": f"{folder}-{split}-{r['id']}", "question": r["question"], "golden_answers": [str(g) for g in golds],
                        "source": folder})
    return out


os.makedirs("data/eval", exist_ok=True)
for name, (folder, split) in EVAL.items():
    rows = load(folder, split)
    with open(f"data/eval/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"eval {name}: {len(rows)} questions")
train = [r for folder, split in TRAIN for r in load(folder, split)]
random.Random(0).shuffle(train)  # mix the two sources
with open("data/train.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(r) + "\n")
print(f"train: {len(train)} questions ({sum(r['source'] == 'nq' for r in train)} NQ, "
      f"{sum(r['source'] == 'hotpotqa' for r in train)} HotpotQA)")
