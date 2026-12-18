"""CPU tests: scoring, corpus storage, retrieval with a flat index, exact re-ranking, the environment, the FAISS
flat-file layout that build_index.py streams, and the paired statistics. No model downloads needed.

    python3 -m pytest -q tests
"""
import json
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import reward as R  # noqa: E402
import retriever as RT  # noqa: E402


def test_normalize_and_em():
    assert R.normalize("The  Beatles!") == "beatles"
    assert R.exact_match("the Beatles", ["Beatles", "John Lennon"]) == 1.0
    assert R.exact_match("Lennon", ["John Lennon"]) == 0.0  # exact, not substring
    assert R.exact_match(None, ["x"]) == 0.0


def test_extract_answer_takes_last_tag():
    assert R.extract_answer("<answer> Paris </answer> wait <answer>Lyon</answer>") == "Lyon"
    assert R.extract_answer("Answer: Paris") is None  # the tag is required
    assert R.extract_answer("<ANSWER>\n1969\n</ANSWER>") == "1969"


def test_reward_needs_a_final_answer_turn():
    ok = [{"role": "assistant", "content": "<answer>Paris</answer>"}]
    cut = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search", "arguments": {"query": "x"}}}]}]
    tool_last = ok + [{"role": "tool", "content": "Doc 1"}]
    assert R.correct_reward([ok, cut, tool_last], [["paris"]] * 3) == [1.0, 0.0, 0.0]


def test_corpus_roundtrip(tmp_path):
    texts = [f'"Title {i}"\nText number {i}.' for i in range(1000)]  # spans several blocks
    assert RT.write_corpus(texts, tmp_path, log_every=0) == 1000
    c = RT.Corpus(tmp_path)
    for i in (0, 255, 256, 999):
        assert c[i] == texts[i]
    assert RT.split_passage(c[7]) == ("Title 7", "Text number 7.")


def test_format_passages_matches_search_r1():
    out = RT.format_passages([{"title": "A", "text": "x"}, {"title": "B", "text": "y"}])
    assert out == "Doc 1(Title: A) x\nDoc 2(Title: B) y"


def test_rerank_recovers_exact_order():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(200, 16)).astype(np.float32)
    q = rng.normal(size=(1, 16)).astype(np.float32)
    exact = np.argsort(-(V @ q[0]))[:3]
    cand = np.array([list(rng.permutation(np.argsort(-(V @ q[0]))[:20])) + [-1]])  # shuffled candidates incl. a miss
    assert list(RT.rerank(q, cand, V.astype(np.float16), 3)[0]) == list(exact)


def test_faiss_flat_layout(tmp_path):
    faiss = pytest.importorskip("faiss")
    x = np.random.default_rng(1).normal(size=(7, 12)).astype(np.float32)
    idx = faiss.IndexFlatIP(12)
    idx.add(x)
    path = os.path.join(tmp_path, "flat.index")
    faiss.write_index(idx, path)
    b = open(path, "rb").read()
    d, ntotal, _, _, _, metric = struct.unpack("<iqqq?i", b[4:37])  # the header build_index.py parses
    (count,) = struct.unpack("<Q", b[37:45])
    assert b[:4] == b"IxFI" and (d, ntotal, metric, count) == (12, 7, faiss.METRIC_INNER_PRODUCT, 84)
    assert np.array_equal(np.frombuffer(b[45:], dtype="<f4").reshape(7, 12), x)


class FakeClient:
    def __init__(self):
        self.seen = []

    def search(self, queries, k=3):
        self.seen += queries
        return [[{"id": 0, "title": "Hey Jude", "text": "Hey Jude was written by Paul McCartney."}] for _ in queries]


def test_env_counts_calls_and_hits():
    from env import SearchEnv, make_prompt
    SearchEnv.client, SearchEnv.max_calls = FakeClient(), 2
    e = SearchEnv()
    e.reset(golden_answers=["Paul McCartney"])
    assert "Doc 1(Title: Hey Jude)" in e.search("who wrote hey jude")
    assert e.hit and e.calls == 1 and e.queries == ["who wrote hey jude"]
    e.search("again")
    assert "No searches left" in e.search("third")
    assert make_prompt("who wrote hey jude")[1]["content"] == "Who wrote hey jude?"


def test_mcnemar():
    from paired import mcnemar
    p, b, c = mcnemar(np.array([1, 1, 1, 1, 1, 0]), np.array([0, 0, 0, 0, 0, 0]))
    assert (b, c) == (5, 0) and abs(p - 2 / 32) < 1e-9
    assert mcnemar(np.array([1, 0]), np.array([1, 0]))[0] == 1.0
