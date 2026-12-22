"""NQ near-duplicates vs train[0:14500]: how many share the gold answer, and how many are in the teacher data.

Run from the repo root: ~/venvs/retr/bin/python -I scripts/leak2.py
"""
import json, re, random, difflib, unicodedata
def norm(s):
    s = unicodedata.normalize('NFKD', s).lower(); return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', s)).strip()
rj = lambda p: [json.loads(l) for l in open(p)]
train = rj('data/train.jsonl')[:14500]
tq = {norm(next(m['content'] for m in e['messages'] if m['role'] == 'user')) for e in rj('runs/teacher_data/rft.jsonl')}
tr = {norm(r['question']): r for r in train}
sub = random.Random(0).sample(rj('data/eval/nq.jsonl'), 1000)
keys = list(tr)
rows = []
for r in sub:
    q = norm(r['question']); qs = set(q.split()); best = (0, None)
    for c in keys:
        if abs(len(c) - len(q)) > 20 or len(qs & set(c.split())) < 0.7 * len(qs): continue
        rt = difflib.SequenceMatcher(None, q, c).ratio()
        if rt > best[0]: best = (rt, c)
    if best[0] > 0.9:
        t = tr[best[1]]
        same = bool({norm(g) for g in r['golden_answers']} & {norm(g) for g in t['golden_answers']})
        rows.append((best[1] in tq, same))
print('nq near-dups vs train[0:14500]:', len(rows), '| nearest in teacher_data:', sum(a for a, _ in rows),
      '| same gold answer:', sum(b for _, b in rows), '| in teacher_data AND same answer:', sum(a and b for a, b in rows))
