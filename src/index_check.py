"""Agreement of the compressed index with exact search, for a grid of nprobe and re-rank candidates, using the
exact top-10 that build_index.py saved for its probe queries (data/index/exact_i.npy).

    python3 src/index_check.py --grid 64,128,256 --cand 50,100,200
"""
import argparse  # flags
import json  # report
import time  # timing

import numpy as np  # arrays

from retriever import Encoder, rerank  # E5 and exact re-scoring

p = argparse.ArgumentParser()
p.add_argument("--index", default="data/index/ivfpq.faiss")
p.add_argument("--vectors", default="data/index/vectors_f16.npy")
p.add_argument("--exact", default="data/index/exact_i.npy")
p.add_argument("--probes", default="data/eval/nq.jsonl")
p.add_argument("--n-probes", type=int, default=500)
p.add_argument("--grid", default="64,128,256")
p.add_argument("--cand", default="50,100,200")
p.add_argument("--ef", default="0")  # HNSW efSearch of the coarse quantizer (0 = 2 x nprobe); several values allowed
p.add_argument("--threads", type=int, default=16)
a = p.parse_args()

import faiss  # the index
faiss.omp_set_num_threads(a.threads)
index = faiss.read_index(a.index)
V = np.load(a.vectors, mmap_mode="r")
E = np.load(a.exact)
P = Encoder(threads=a.threads)([json.loads(l)["question"] for l in open(a.probes)][:a.n_probes])
ivf = faiss.extract_index_ivf(index)
out = {}
hnsw = faiss.downcast_index(ivf.quantizer)  # IVF..._HNSW32: the centroid search is itself approximate
for nprobe in map(int, a.grid.split(",")):
  for ef in map(int, a.ef.split(",")):
    for cand in map(int, a.cand.split(",")):
        ivf.nprobe = nprobe
        if hasattr(hnsw, "hnsw"):
            hnsw.hnsw.efSearch = ef or 2 * nprobe
        for rep in range(2):  # second pass is warm (page cache), report it
            t = time.time()
            _, I = index.search(P, cand)
            I = rerank(P, I, V, 3)
            ms = 1000 * (time.time() - t) / len(P)
        ov = float(np.mean([len(set(x) & set(y[:3])) / 3 for x, y in zip(I.tolist(), E.tolist())]))
        key = f"{nprobe}/ef{ef or 2 * nprobe}/cand{cand}"
        out[key] = {"top3_overlap": round(ov, 4), "top1_same": round(float(np.mean(I[:, 0] == E[:, 0])), 4), "ms_per_query": round(ms, 2)}
        print(key, out[key], flush=True)
json.dump(out, open("data/index/check.json", "w"), indent=1)
