"""Stream Search-R1's wiki-18 corpus (21M passages; a 5.1 GB .jsonl.gz that is really a gzipped tar of one
wiki_dump.jsonl) from Hugging Face or a downloaded copy into compressed blocks.

Nothing is saved but the output (about 5-6 GB): data/corpus/{blocks.bin, offsets.npy, meta.json}.
Passage i of the output is line i of wiki-18.jsonl, which is row i of the E5 index (checked against the "id" field).

    python3 src/build_corpus.py --out data/corpus
"""
import argparse  # flags
import json  # lines
import tarfile  # the Hub file is a gzipped tar holding one jsonl

from retriever import write_corpus  # block writer

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/corpus")
p.add_argument("--repo", default="datasets/PeterJinGo/wiki-18-corpus/wiki-18.jsonl.gz")  # path on the Hub
p.add_argument("--limit", type=int, default=None)  # stop early (smoke test)
p.add_argument("--local", default=None)  # a downloaded wiki-18.jsonl.gz instead of streaming
args = p.parse_args()

from huggingface_hub import HfFileSystem  # streaming reads from the Hub


def passages():
    src = open(args.local, "rb") if args.local else HfFileSystem().open(args.repo, "rb", block_size=16 << 20)
    with src as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
        member = next(m for m in tar if m.name.endswith(".jsonl"))  # wiki_dump.jsonl (14.4 GB)
        print("reading", member.name, f"{member.size / 1e9:.1f} GB", flush=True)
        lines = tar.extractfile(member)  # streamed, never written to disk
        first = None  # id of line 0 (ids are consecutive; the index row is the line number)
        for n, line in enumerate(lines):
            d = json.loads(line)  # {"id": "0", "contents": "\"Title\"\ntext"}
            first = int(d["id"]) if first is None else first
            assert int(d["id"]) - first == n, f"id {d['id']} at line {n}: ids are not consecutive"
            yield d["contents"]
            if args.limit and n + 1 >= args.limit:
                return


print("passages:", write_corpus(passages(), args.out), "->", args.out)
