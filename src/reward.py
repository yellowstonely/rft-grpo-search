"""Answer extraction and exact match, the same checks Search-R1 uses (SQuAD-style normalisation).

A question can have several gold answers (NQ lists aliases); an answer is right when it matches any of them.
"""
import re  # patterns
import string  # punctuation

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)  # the final answer tag


def normalize(s):
    """Lowercase, drop punctuation and the articles a/an/the, collapse spaces (SQuAD / Search-R1 normalisation)."""
    s = s.lower()  # case
    s = "".join(ch for ch in s if ch not in set(string.punctuation))  # punctuation
    s = re.sub(r"\b(a|an|the)\b", " ", s)  # articles
    return " ".join(s.split())  # spaces


def extract_answer(text):
    """The text inside the last <answer>...</answer> in `text`, stripped; None if there is none."""
    hits = ANSWER_RE.findall(text or "")  # every answer tag
    return hits[-1].strip() if hits else None  # the last one


def final_text(messages):
    """Content of the episode's final assistant turn, or None if the episode did not end with an answer turn."""
    if not messages:
        return None
    last = messages[-1]  # the last message
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return None  # ended on a tool call or a tool result: cut off
    return last.get("content") or ""


def exact_match(pred, golds):
    """1.0 if `pred` equals any gold answer after normalisation, else 0.0."""
    if pred is None:
        return 0.0
    p = normalize(pred)  # normalised prediction
    return 1.0 if any(p == normalize(g) for g in golds) else 0.0


def correct_reward(completions, golden_answers, **kwargs):
    """GRPO reward: 1 for an exact-match answer, 0 otherwise (no format bonus, no partial credit)."""
    return [exact_match(extract_answer(final_text(c)), g) for c, g in zip(completions, golden_answers)]
