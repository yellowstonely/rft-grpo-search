"""Train/test overlap check: exact and near-duplicate eval questions vs training sources.

Run from the repo root: ~/venvs/retr/bin/python -I scripts/leak.py
"""
import json, re, random, difflib, unicodedata

def eval_questions(name, n):
    # same subset as src/common.py eval_questions (seed 0), without importing trl
    rows = [json.loads(l) for l in open(f'data/eval/{name}.jsonl')]
    return random.Random(0).sample(rows, n) if n < len(rows) else rows
def norm(s):
    s = unicodedata.normalize('NFKD', s).lower()
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', s)).strip()
def rj(p): return [json.loads(l) for l in open(p)]
def user_q(ep): return next(m['content'] for m in ep['messages'] if m['role'] == 'user')
teacher = rj('runs/teacher_data/rft.jsonl'); multi = rj('runs/rft_multi_data/rft.jsonl')
train = rj('data/train.jsonl')[:14500]
srcs = {'teacher_data': [user_q(e) for e in teacher], 'rft_multi_data': [user_q(e) for e in multi],
        'train[0:14500]': [r['question'] for r in train]}
S = {k: set(map(norm, v)) for k, v in srcs.items()}
print({k: (len(v), len(S[k])) for k, v in srcs.items()})
teacher_by_q = {}
for e in teacher: teacher_by_q.setdefault(norm(user_q(e)), []).append(e)
allsrc = sorted(set().union(*S.values()))
by_len = {}
for q in allsrc: by_len.setdefault(len(q) // 10, []).append(q)
for name in ['nq', 'hotpotqa', '2wiki', 'musique', 'bamboogle']:
    full = rj(f'data/eval/{name}.jsonl'); sub = eval_questions(name, 1000)
    fullq = set(norm(r['question']) for r in full)
    exact = {k: len(fullq & S[k]) for k in S}
    # near-dup on the 1000 subset vs union of sources, with a length/token-overlap prefilter
    near = 0; ex_sub = 0; examples = []
    for r in sub:
        q = norm(r['question'])
        if any(q in s for s in S.values()): ex_sub += 1; continue
        cands = by_len.get(len(q)//10, []) + by_len.get(len(q)//10 - 1, []) + by_len.get(len(q)//10 + 1, [])
        qs = set(q.split())
        best = 0; bq = None
        for c in cands:
            if len(qs & set(c.split())) < 0.7 * max(len(qs), 1): continue
            rt = difflib.SequenceMatcher(None, q, c).ratio()
            if rt > best: best, bq = rt, c
        if best > 0.9:
            near += 1
            if len(examples) < 3: examples.append((r['question'], bq, round(best, 3)))
    # gold answers inside teacher tool results for the same question text
    gold_hits = 0
    for r in sub:
        for e in teacher_by_q.get(norm(r['question']), []):
            tool = ' '.join(m['content'] for m in e['messages'] if m['role'] == 'tool').lower()
            if any(g.lower() in tool for g in r['golden_answers']): gold_hits += 1; break
    print(f"{name}: full {len(full)} exact overlaps {exact} | subset 1000: exact {ex_sub}, "
          f"near-dup(>0.9) {near}, gold-in-teacher-tools {gold_hits}")
    for x in examples: print('   near:', x)
