"""The search environment: one tool, `search`, over 2018 Wikipedia (Search-R1's corpus and retriever).

TRL's GRPOTrainer drives it through `environment_factory`: it makes one SearchEnv per episode, calls
reset(**dataset_row), and exposes the public methods (here only `search`) as tools. eval.py and rft_sample.py
use the same class through agent_loop.py, so what we measure is what GRPO trains.
"""
from reward import normalize  # answer normalisation (for the retrieval-hit diagnostic)
from retriever import Client, format_passages  # retrieval server client, Search-R1 passage format

SYSTEM = ("Answer the question. You can search Wikipedia with the search tool as many times as you need. "
          "Each search returns the top 3 passages. When you know the answer, reply with only the answer inside "
          "<answer> and </answer>, for example <answer> Beijing </answer>. The answer should be short: a name, "
          "a date, a number or a short phrase.")


# Used only while sampling RFT data for the multi-search arm (rft_sample.py --sample-system multi). The episodes
# it produces are saved under the plain SYSTEM prompt above, so the fine-tuned model must search more than once
# without being told to (context distillation).
SYSTEM_MULTI = ("Answer the question by searching Wikipedia with the search tool. Each search returns the top 3 "
                "passages. Search more than once before you answer: if the question involves more than one person, "
                "place, work or event, search for each one separately; if the first passages leave out a detail, "
                "search again for that detail. Use what one search tells you (for example a name) in the next query. "
                "When you know the answer, reply with only the answer inside <answer> and </answer>, for example "
                "<answer> Beijing </answer>. The answer should be short: a name, a date, a number or a short phrase.")


def make_prompt(question, system=SYSTEM):
    """Chat messages for one question."""
    q = question.strip()
    q = q[0].upper() + q[1:] if q else q  # NQ questions are lowercase
    if not q.endswith("?"):
        q += "?"
    return [{"role": "system", "content": system}, {"role": "user", "content": q}]


class SearchEnv:
    """One episode's environment. Class attributes are set by the training or evaluation script."""

    max_calls = 4  # searches allowed per episode
    topk = 3  # passages per search (Search-R1 uses 3)
    client = None  # retrieval client, shared by all episodes

    def reset(self, golden_answers=None, **kwargs):
        """Start an episode (TRL passes the dataset row as keyword arguments)."""
        if SearchEnv.client is None:
            SearchEnv.client = Client()  # RETRIEVER_URL or localhost:8000
        self.golds = [normalize(g) for g in (golden_answers or [])]  # for the hit diagnostic only
        self.calls = 0  # tool calls so far
        self.queries = []  # what it searched for
        self.result_words = 0  # words of search results let into the context
        self.hit = False  # did any retrieved passage contain a gold answer?
        return None  # nothing appended to the prompt

    def search(self, query: str) -> str:
        """
        Search Wikipedia.

        Args:
            query: The search query, for example a name, a title or a short question.

        Returns:
            The top 3 Wikipedia passages, one per line, each with its article title.
        """
        self.calls += 1
        if self.calls > self.max_calls:
            return "No searches left. Reply with your final answer now."
        q = str(query).strip()
        self.queries.append(q)
        docs = self.client.search([q], self.topk)[0]  # top-k passages
        out = format_passages(docs)
        self.result_words += len(out.split())
        if self.golds and not self.hit:
            text = " " + normalize(out) + " "  # normalised text of the passages
            self.hit = any(g and f" {g} " in text for g in self.golds)
        return out


def tool_schemas(env_cls=SearchEnv):
    """The JSON schemas the chat template shows the model (what TRL derives from the environment's methods)."""
    from transformers.utils import get_json_schema  # the helper TRL and apply_chat_template use
    return [get_json_schema(env_cls().search)]
