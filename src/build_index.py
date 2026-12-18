"""Compress Search-R1's flat E5 index (64.6 GB, 21M x 768 float32) into IVF-PQ, streaming it once from Hugging Face.

By default the flat index never touches the disk; with --local-dir it is read from a downloaded copy. Steps:
  1. Read the FAISS header and check it is a flat inner-product index of 768-d vectors.
  2. Train OPQ + IVF + PQ on vectors sampled from random places in the file (range requests).
  3. Stream every vector in order and add it. In the same pass, compute the EXACT top-10 of a set of probe
     queries (real benchmark questions), so step 4 can measure what the compression costs.
  4. Search the probes in the compressed index and report agreement with the exact top-3 at several nprobe.
Checkpoints every --ckpt vectors, so a dropped connection resumes with --resume.

    python3 src/build_index.py --out data/index --probes data/eval/nq.jsonl
"""
import argparse  # flags
import json  # state and report
import os  # paths
import struct  # FAISS header
import time  # progress

import numpy as np  # vectors

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/index")
p.add_argument("--repo", default="datasets/PeterJinGo/wiki-18-e5-index")  # Hub folder
p.add_argument("--local-dir", default=None)  # read the pieces from this folder (hf download) instead of streaming
p.add_argument("--parts", default="part_aa,part_ab")  # `split` pieces of e5_Flat.index, in order
p.add_argument("--factory", default="OPQ96,IVF32768_HNSW32,PQ96")  # about 96 bytes per passage
p.add_argument("--train", type=int, default=1_000_000)  # training vectors
p.add_argument("--chunk", type=int, default=65_536)  # vectors per streamed read
p.add_argument("--ckpt", type=int, default=2_000_000)  # checkpoint every this many vectors
p.add_argument("--probes", default="data/eval/nq.jsonl")  # questions used as probe queries
p.add_argument("--n-probes", type=int, default=500)
p.add_argument("--threads", type=int, default=28)
p.add_argument("--limit", type=int, default=None)  # stop after this many vectors (smoke test)
p.add_argument("--resume", action="store_true")
p.add_argument("--no-f16", action="store_true")  # skip the float16 copy used to re-rank (saves 32 GB of disk)
args = p.parse_args()

import faiss  # the index
from huggingface_hub import HfFileSystem  # range reads from the Hub

faiss.omp_set_num_threads(args.threads)
os.makedirs(args.out, exist_ok=True)
if args.local_dir:  # already downloaded: same API, local files
    import fsspec
    fs, root = fsspec.filesystem("file"), args.local_dir
else:
    fs, root = HfFileSystem(), args.repo
parts = [f"{root}/{x}" for x in args.parts.split(",")]
sizes = [fs.size(x) for x in parts]  # bytes per piece
starts = np.cumsum([0] + sizes)  # where each piece begins in the whole file


class Reader:
    """Reads byte ranges of the concatenated pieces, reopening a piece after a network error."""

    def __init__(self, block_size=64 << 20):
        self.handles, self.block_size = {}, block_size  # bytes fetched per request (fsspec read-ahead)

    def read(self, off, n):
        out = b""
        while n > 0:
            k = int(np.searchsorted(starts, off, side="right") - 1)  # which piece
            take = min(n, int(starts[k + 1] - off))  # bytes from this piece
            for attempt in range(8):
                try:
                    if k not in self.handles:
                        self.handles[k] = fs.open(parts[k], "rb", block_size=self.block_size)
                    h = self.handles[k]
                    h.seek(int(off - starts[k]))
                    data = h.read(take)
                    assert len(data) == take, "short read"
                    break
                except Exception as e:  # dropped connection: reopen and retry
                    print("read error, retrying:", e, flush=True)
                    self.handles.pop(k, None)
                    time.sleep(2 ** attempt)
            else:
                raise RuntimeError("could not read the index")
            out += data
            off, n = off + take, n - take
        return out


R = Reader()  # sequential streaming: large read-ahead
S = Reader(block_size=8 << 20)  # random training samples: small read-ahead, or each sample would fetch 64 MB
head = R.read(0, 45)  # fourcc, d, ntotal, 2 dummies, is_trained, metric, vector length
fourcc = head[:4]
d, ntotal, _, _, _, metric = struct.unpack("<iqqq?i", head[4:37])
(count,) = struct.unpack("<Q", head[37:45])
assert fourcc == b"IxFI" and metric == faiss.METRIC_INNER_PRODUCT, (fourcc, metric)  # flat inner product
assert count == ntotal * d and 45 + 4 * count == starts[-1], "unexpected layout"  # floats follow the header
print(f"flat index: {ntotal:,} vectors of dim {d}", flush=True)
N = min(ntotal, args.limit or ntotal)  # vectors to add
f16_path = os.path.join(args.out, "vectors_f16.npy")  # exact vectors (float16) for re-ranking the IVF-PQ candidates


def vectors(i, n, reader=R):
    """Vectors i..i+n as a float32 array (n, d)."""
    return np.frombuffer(reader.read(45 + 4 * d * i, 4 * d * n), dtype="<f4").reshape(n, d)


# probe queries: real questions, embedded with the same E5 encoder the retriever uses
from retriever import Encoder  # E5 query encoder
probe_q = [json.loads(l)["question"] for l in open(args.probes)][:args.n_probes]
P = Encoder(threads=args.threads)(probe_q)  # (m, d)

state_path = os.path.join(args.out, "state.json")
if args.resume and os.path.exists(state_path):
    st = json.load(open(state_path))
    index = faiss.read_index(os.path.join(args.out, "partial.faiss"))
    top_s, top_i = np.load(os.path.join(args.out, "exact_s.npy")), np.load(os.path.join(args.out, "exact_i.npy"))
    pos = st["pos"]
    print("resuming at", pos, flush=True)
else:
    rng = np.random.default_rng(0)
    seg = 2000  # consecutive vectors per random read (6 MB)
    picks = np.sort(rng.choice(ntotal // seg, size=args.train // seg, replace=False))  # random segments
    t = time.time()
    X = np.concatenate([vectors(int(s) * seg, seg, S) for s in picks])  # training sample
    print(f"sampled {len(X):,} training vectors in {time.time() - t:.0f} s", flush=True)
    index = faiss.index_factory(d, args.factory, faiss.METRIC_INNER_PRODUCT)
    t = time.time()
    index.train(X)
    print(f"trained {args.factory} in {time.time() - t:.0f} s", flush=True)
    del X
    top_s = np.full((len(P), 10), -np.inf, dtype=np.float32)  # running exact top-10 scores
    top_i = np.full((len(P), 10), -1, dtype=np.int64)  # and their ids
    pos = 0

F16 = None if args.no_f16 else np.lib.format.open_memmap(f16_path, mode="r+" if pos else "w+", dtype=np.float16, shape=(N, d))
t = time.time()
while pos < N:
    n = min(args.chunk, N - pos)
    X = vectors(pos, n)
    index.add(X)  # ids are positions: added in order
    if F16 is not None:
        F16[pos:pos + n] = X.astype(np.float16)  # exact copy, half precision
    s = P @ X.T  # exact scores of the probes against this chunk, (m, n)
    j = np.argpartition(-s, 10, axis=1)[:, :10]  # chunk top-10
    cs = np.concatenate([top_s, np.take_along_axis(s, j, 1)], 1)  # merge with the running top-10
    ci = np.concatenate([top_i, j + pos], 1)
    o = np.argsort(-cs, axis=1)[:, :10]
    top_s, top_i = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)
    pos += n
    if pos % args.ckpt < args.chunk or pos == N:
        rate = pos / max(1e-9, time.time() - t)
        print(f"{pos:,}/{N:,} vectors, {(N - pos) / max(rate, 1) / 60:.0f} min left", flush=True)
        if F16 is not None:
            F16.flush()
        faiss.write_index(index, os.path.join(args.out, "partial.faiss"))
        np.save(os.path.join(args.out, "exact_s.npy"), top_s)
        np.save(os.path.join(args.out, "exact_i.npy"), top_i)
        json.dump({"pos": pos}, open(state_path, "w"))

faiss.write_index(index, os.path.join(args.out, "ivfpq.faiss"))
report = {"factory": args.factory, "vectors": int(index.ntotal), "bytes": os.path.getsize(os.path.join(args.out, "ivfpq.faiss")),
          "probes": len(P), "probe_file": args.probes, "nprobe": {}}
ivf = faiss.extract_index_ivf(index)
from retriever import rerank  # exact re-scoring of candidates
for nprobe, cand in [(n, c) for n in (16, 32, 64, 128) for c in ((3,) if F16 is None else (3, 50))]:
    ivf.nprobe = nprobe
    t = time.time()
    _, I = index.search(P, cand)
    if cand > 3:
        I = rerank(P, I, F16, 3)  # top-3 after exact re-scoring
    ms = 1000 * (time.time() - t) / len(P)
    rec = float(np.mean([len(set(a) & set(b[:3])) / 3 for a, b in zip(I.tolist(), top_i.tolist())]))  # top-3 overlap
    top1 = float(np.mean(I[:, 0] == top_i[:, 0]))  # same best passage
    report["nprobe"][f"{nprobe}/cand{cand}"] = {"top3_overlap": round(rec, 4), "top1_same": round(top1, 4), "ms_per_query": round(ms, 2)}
    print(nprobe, cand, report["nprobe"][f"{nprobe}/cand{cand}"], flush=True)
json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=1)
for f in ("partial.faiss", "state.json"):
    os.remove(os.path.join(args.out, f))  # the finished index replaces the checkpoint
print("saved", os.path.join(args.out, "ivfpq.faiss"))
