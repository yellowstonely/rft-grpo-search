"""Dense Wikipedia retrieval as in Search-R1: E5-base-v2 embeddings over the 2018 DPR Wikipedia dump (21M passages).

Search-R1 ships a flat FAISS index (64.6 GB of float32 vectors). It does not fit on a 16 GB-RAM laptop, so
build_index.py streams it once from Hugging Face and compresses it into an IVF-PQ index (about 2 GB). The same
pass computes the exact top-k for a set of probe queries, so the compressed index's agreement with the flat one
is measured, not assumed. It also keeps a float16 copy of the vectors on disk (32 GB, memory-mapped): the
retriever takes 50 IVF-PQ candidates and re-scores them exactly, which brings the top-3 back close to the flat index.

Three pieces:
  - Corpus: the passages, stored as zlib-compressed blocks (build_corpus.py writes them).
  - Retriever: query encoder (E5 on CPU) + FAISS index + corpus, in one process.
  - serve() / Client: the retriever behind a small HTTP server, so trainers and evaluators share one copy.

    python3 src/retriever.py serve --index data/index/ivfpq.faiss --corpus data/corpus --port 8000
"""
import argparse  # flags
import json  # HTTP bodies
import os  # paths
import threading  # server lock
import urllib.request  # client
import zlib  # corpus blocks
from collections import OrderedDict  # LRU caches
from functools import lru_cache  # block cache

import numpy as np  # offsets

E5 = "intfloat/e5-base-v2"  # Search-R1's retriever
BLOCK = 256  # passages per compressed corpus block


class Corpus:
    """Passages by integer id: blocks.bin holds zlib(json list of strings), offsets.npy the block boundaries."""

    def __init__(self, folder):
        self.offsets = np.load(os.path.join(folder, "offsets.npy"))  # nblocks + 1 byte offsets
        self.f = open(os.path.join(folder, "blocks.bin"), "rb")  # compressed blocks
        self.lock = threading.Lock()  # one reader at a time on the file handle
        self.n = int(json.load(open(os.path.join(folder, "meta.json")))["passages"])  # passage count

    @lru_cache(maxsize=4096)
    def block(self, b):
        """The passages of block b, as a list of strings."""
        lo, hi = int(self.offsets[b]), int(self.offsets[b + 1])  # byte range
        with self.lock:
            self.f.seek(lo)
            raw = self.f.read(hi - lo)
        return json.loads(zlib.decompress(raw))

    def __getitem__(self, i):
        return self.block(i // BLOCK)[i % BLOCK]  # "\"Title\"\ntext"


def write_corpus(passages, folder, log_every=1_000_000):
    """Write an iterable of passage strings as Corpus blocks; returns the passage count."""
    os.makedirs(folder, exist_ok=True)
    offsets, buf, n = [0], [], 0
    with open(os.path.join(folder, "blocks.bin"), "wb") as out:
        for text in passages:
            buf.append(text)
            n += 1
            if len(buf) == BLOCK:
                out.write(zlib.compress(json.dumps(buf).encode(), 6))
                offsets.append(out.tell())
                buf = []
            if log_every and n % log_every == 0:
                print(f"{n:,} passages, {out.tell() / 1e9:.2f} GB", flush=True)
        if buf:
            out.write(zlib.compress(json.dumps(buf).encode(), 6))
            offsets.append(out.tell())
    np.save(os.path.join(folder, "offsets.npy"), np.array(offsets, dtype=np.int64))
    json.dump({"passages": n, "block": BLOCK}, open(os.path.join(folder, "meta.json"), "w"))
    return n


def rerank(Q, cand, vectors, k):
    """Exact re-scoring: for each query row of Q (n, d), the k best of its candidate ids `cand` (n, c) by the
    inner product with the stored float16 vectors. Candidates of -1 (no hit) are ignored."""
    out = []
    for q, ids in zip(Q, cand):
        ids = np.array([i for i in ids if i >= 0], dtype=np.int64)  # real hits
        order = np.argsort(ids)  # sorted reads are faster on a memmap
        s = vectors[ids[order]].astype(np.float32) @ q  # exact scores
        best = ids[order][np.argsort(-s)[:k]]
        out.append(list(best) + [-1] * (k - len(best)))
    return np.array(out, dtype=np.int64)


def split_passage(contents):
    """(title, text) from a wiki-18 passage, whose first line is the quoted title."""
    lines = contents.split("\n")  # title line, then text
    return lines[0].strip().strip('"'), "\n".join(lines[1:]).strip()


def format_passages(docs):
    """The text the search tool returns, in Search-R1's format: one "Doc i(Title: ...) text" line per passage."""
    return "\n".join(f"Doc {i + 1}(Title: {d['title']}) {d['text']}" for i, d in enumerate(docs))


class Encoder:
    """E5 query encoder: "query: " prefix, mean pooling over real tokens, L2 normalised (as Search-R1)."""

    def __init__(self, name=E5, device="cpu", threads=None):
        import torch  # inference
        from transformers import AutoModel, AutoTokenizer  # E5 weights
        if threads:
            torch.set_num_threads(threads)  # CPU threads for the encoder
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(name)  # tokenizer
        self.model = AutoModel.from_pretrained(name).to(device).eval()  # encoder

    def __call__(self, texts, prefix="query: ", max_length=256, batch=64):
        out = []  # embeddings per batch
        with self.torch.no_grad():
            for s in range(0, len(texts), batch):
                enc = self.tok([prefix + t for t in texts[s:s + batch]], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(self.device)  # token ids
                h = self.model(**enc).last_hidden_state  # (batch, tokens, 768)
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)  # (batch, tokens, 1): 1 on real tokens
                e = (h * m).sum(1) / m.sum(1)  # mean pooling, (batch, 768)
                out.append(self.torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype="float32")


class Retriever:
    """Query -> top-k passages, with an LRU cache (GRPO groups repeat the same queries a lot)."""

    def __init__(self, index_path, corpus_folder, nprobe=512, threads=None, cache=200_000, vectors=None, cand=50, ef=0):
        import faiss  # the index
        if threads:
            faiss.omp_set_num_threads(threads)
        self.index = faiss.read_index(index_path)  # IVF-PQ (or flat, for tests)
        try:
            ivf = faiss.extract_index_ivf(self.index)
            ivf.nprobe = nprobe  # IVF lists searched per query
            q = faiss.downcast_index(ivf.quantizer)
            if hasattr(q, "hnsw"):
                q.hnsw.efSearch = max(q.hnsw.efSearch, ef or 2 * nprobe)  # the centroid search must find nprobe good lists
        except Exception:
            pass  # flat index: nothing to set
        self.corpus = Corpus(corpus_folder)  # passages
        self.vectors = np.load(vectors, mmap_mode="r") if vectors and os.path.exists(vectors) else None  # float16 exact copy
        self.cand = cand  # IVF-PQ candidates re-scored exactly (when vectors are given)
        self.encoder = Encoder(threads=threads)  # E5 on CPU
        self.cache, self.cache_size = OrderedDict(), cache  # (query, k) -> docs
        self.lock = threading.Lock()  # encoder and index are not shared across threads

    def search(self, queries, k=3):
        """List (per query) of k dicts {id, title, text}."""
        todo = [q for q in dict.fromkeys(queries) if (q, k) not in self.cache]  # unseen queries, deduplicated
        if todo:
            with self.lock:
                emb = self.encoder(todo)  # (n, 768)
                if self.vectors is None:
                    _, ids = self.index.search(emb, k)  # (n, k) passage ids
                else:
                    _, ids = self.index.search(emb, max(k, self.cand))  # candidates
                    ids = rerank(emb, ids, self.vectors, k)  # exact top-k among them
            for q, row in zip(todo, ids):
                docs = []
                for i in row:
                    if i < 0:
                        continue  # fewer than k hits
                    title, text = split_passage(self.corpus[int(i)])
                    docs.append({"id": int(i), "title": title, "text": text})
                self.cache[(q, k)] = docs
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)  # drop the oldest
        out = []
        for q in queries:
            self.cache.move_to_end((q, k))  # recently used
            out.append(self.cache[(q, k)])
        return out


def serve(retriever, port):
    """POST /search {"queries": [...], "k": 3} -> {"results": [[{id, title, text}, ...], ...]}."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # stdlib server

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))  # request
            res = retriever.search([str(q) for q in body["queries"]], int(body.get("k", 3)))  # passages
            data = json.dumps({"results": res}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass  # quiet

    print(f"retriever on http://127.0.0.1:{port}/search", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


class Client:
    """Talks to serve(). The URL comes from RETRIEVER_URL (default http://127.0.0.1:8000/search)."""

    def __init__(self, url=None):
        self.url = url or os.environ.get("RETRIEVER_URL", "http://127.0.0.1:8000/search")

    def search(self, queries, k=3):
        req = urllib.request.Request(self.url, data=json.dumps({"queries": queries, "k": k}).encode(),
                                     headers={"Content-Type": "application/json"})  # POST
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["results"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["serve", "query"])
    p.add_argument("--index", default="data/index/ivfpq.faiss")  # FAISS index
    p.add_argument("--corpus", default="data/corpus")  # build_corpus.py output
    p.add_argument("--vectors", default="data/index/vectors_f16.npy")  # exact vectors for re-ranking ("" = off)
    p.add_argument("--cand", type=int, default=50)  # candidates to re-rank
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--nprobe", type=int, default=512)  # IVF lists per query (97% top-3 agreement with exact search)
    p.add_argument("--ef", type=int, default=0)  # HNSW efSearch for the centroid search (0 = 2 x nprobe)
    p.add_argument("--threads", type=int, default=16)  # CPU threads (leave some for the trainer)
    p.add_argument("--q", default="who wrote the song hey jude")  # for `query`
    a = p.parse_args()
    if a.cmd == "query":  # one-off check through a running server
        print(format_passages(Client(f"http://127.0.0.1:{a.port}/search").search([a.q])[0]))
    else:
        serve(Retriever(a.index, a.corpus, nprobe=a.nprobe, threads=a.threads, vectors=a.vectors, cand=a.cand, ef=a.ef), a.port)
