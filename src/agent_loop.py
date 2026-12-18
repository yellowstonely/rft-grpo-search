"""Multi-turn agent episodes outside the trainer, built exactly the way TRL's GRPOTrainer builds them.

Used for evaluation (eval.py) and for rejection sampling (rft_sample.py). Ported from the agentic RL
hands-on, where this loop was checked token for token against TRL's. It must match training, or what we
measure is not what GRPO optimises. Same as TRL 1.19's tool loop:
  - the prompt is rendered once with the chat template (tools in the system turn, thinking off);
  - after each assistant turn, tool results are appended as token ids (token in, token out: no re-tokenising);
  - the whole completion (assistant turns plus tool results) shares one budget, `max_completion_length`;
    a tool result that would overflow it is dropped and the episode ends there, unanswered.
Two generation backends: Hugging Face `generate` (CPU tiny model, or any GPU) and vLLM (GPU, fast).
"""
import torch  # generation with Hugging Face
from trl.chat_template_utils import add_response_schema, get_training_chat_template, is_chat_template_prefix_preserving, parse_response  # TRL's own helpers

from env import SearchEnv  # the environment (its public methods are the tools)


class Renderer:
    """Chat-template work shared by both backends: prompt ids, tool-result suffix ids, parsing a turn."""

    def __init__(self, tokenizer, env_cls=SearchEnv):
        self.tok = add_response_schema(tokenizer)  # lets TRL parse <tool_call> blocks, as in training
        self.kw = {"enable_thinking": False}  # Qwen3 without thinking, as in training
        # TRL swaps in a prefix-preserving template for multi-turn training; we do the same
        self.template = None if is_chat_template_prefix_preserving(tokenizer) else get_training_chat_template(tokenizer)
        e = env_cls()  # an environment only to name the tools
        self.env_cls, self.names = env_cls, ["search"]  # which tools exist
        self.tools = [getattr(e, n) for n in self.names]  # TRL derives the tool schemas from these methods
        self.eos = tokenizer.eos_token_id  # <|im_end|> for Qwen3: a turn ends here

    def prompt_ids(self, messages):
        """Token ids of the prompt, ending with the assistant header."""
        return self.tok.apply_chat_template(messages, tools=self.tools, add_generation_prompt=True, tokenize=True,
                                            return_dict=False, chat_template=self.template, **self.kw)

    def suffix_ids(self, tool_messages):
        """Token ids that close the assistant turn's tool calls with their results and open the next assistant turn
        (the same construction as GRPOTrainer._get_tool_suffix_ids)."""
        dummy = [{"role": "user", "content": "dummy"},
                 {"role": "assistant", "content": "", "tool_calls": [
                     {"type": "function", "function": {"name": tool_messages[0]["name"], "arguments": {}}}]}]
        a = self.tok.apply_chat_template(dummy, tokenize=True, return_dict=False, chat_template=self.template, **self.kw)
        b = self.tok.apply_chat_template(dummy + tool_messages, add_generation_prompt=True, tokenize=True,
                                         return_dict=False, chat_template=self.template, **self.kw)
        while not self.tok.decode(a[-1:]).strip():  # drop the newline after <|im_end|>
            a = a[:-1]
        assert b[:len(a)] == a, "chat template is not prefix-preserving"  # same check as TRL
        s = b[len(a):]  # what follows the assistant turn
        return s[1:] if s and s[0] == self.eos else s  # the turn already ends with <|im_end|>

    def parse(self, ids, prefix):
        """One assistant turn as a message dict (with "tool_calls" when it called tools)."""
        return parse_response(self.tok, ids, prefix=prefix, tools=self.tools)


class HFBackend:
    """Sampling with Hugging Face `generate`, batched with left padding."""

    def __init__(self, model, tokenizer, batch=64):
        self.model, self.tok, self.batch = model, tokenizer, batch  # model on its device

    @torch.no_grad()
    def generate(self, prompts, max_tokens, temperature, seed):
        out = []  # new token ids per prompt
        dev = next(self.model.parameters()).device  # cpu or cuda
        torch.manual_seed(seed)  # reproducible sampling
        for s in range(0, len(prompts), self.batch):
            chunk = prompts[s:s + self.batch]  # one batch
            L = max(len(p) for p in chunk)  # longest prompt
            ids = torch.tensor([[self.tok.pad_token_id] * (L - len(p)) + p for p in chunk], device=dev)  # left padding
            mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in chunk], device=dev)  # attention mask
            g = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max(max_tokens[s:s + self.batch]),
                                    do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                                    top_p=1.0, top_k=0, eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id)
            for j, row in enumerate(g[:, L:].tolist()):
                if self.tok.eos_token_id in row:
                    row = row[:row.index(self.tok.eos_token_id) + 1]  # keep the <|im_end|> that ends the turn
                else:
                    row = [t for t in row if t != self.tok.pad_token_id]  # cut-off turn: drop padding
                out.append(row[:max_tokens[s + j]])  # never past this episode's budget
        return out


class VLLMBackend:
    """Sampling with vLLM from token ids (GPU)."""

    def __init__(self, model_path, mem=0.6, max_len=4096):
        from vllm import LLM  # imported here so CPU runs never need vLLM
        self.llm = LLM(model=model_path, gpu_memory_utilization=mem, max_model_len=max_len, seed=0)  # load on the GPU

    def generate(self, prompts, max_tokens, temperature, seed):
        from vllm import SamplingParams, TokensPrompt  # vLLM's input and sampling types
        sps = [SamplingParams(temperature=temperature, top_p=1.0, top_k=-1, max_tokens=m, seed=seed + i)
               for i, m in enumerate(max_tokens)]  # one per episode (its own budget)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sps, use_tqdm=False)  # batched
        return [list(o.outputs[0].token_ids) for o in outs]  # new ids (vLLM keeps the stop token <|im_end|>)


def run_episodes(rows, backend, renderer, max_completion_length=3072, temperature=1.0, max_turns=8,
                 max_calls=4, seed=0):
    """Play one episode per row; returns one dict per episode with its messages, token ids and outcome."""
    E = renderer.env_cls  # the environment class
    E.max_calls = max_calls  # search budget, as in training
    eps = []  # episode states
    for r in rows:
        env = E()  # fresh environment
        env.reset(**r)  # this question's wiki
        p = renderer.prompt_ids(r["prompt"])  # prompt ids
        eps.append(dict(row=r, env=env, prompt_ids=p, completion_ids=[], tool_mask=[], messages=[], done=False,
                        truncated=False, calls=0))
    for turn in range(max_turns + 1):
        live = [e for e in eps if not e["done"]]  # episodes still running
        if not live:
            break
        prompts = [e["prompt_ids"] + e["completion_ids"] for e in live]  # full context so far
        budgets = [max_completion_length - len(e["completion_ids"]) for e in live]  # tokens left
        new = backend.generate(prompts, budgets, temperature, seed + 7919 * turn)  # one assistant turn each
        parsed = [renderer.parse(ids, pr) for ids, pr in zip(new, prompts)]  # what each said
        warm = [str((c.get("function", c).get("arguments") or {}).get("query", "")) for m in parsed
                for c in (m.get("tool_calls") or []) if isinstance(c.get("function", c).get("arguments"), dict)]
        if warm and E.client is not None:
            E.client.search(warm, E.topk)  # one batched request fills the server cache for this turn's calls
        for e, ids, pr, msg in zip(live, new, prompts, parsed):
            e["completion_ids"] += ids  # the model's tokens
            e["tool_mask"] += [1] * len(ids)  # trained on
            e["messages"].append(msg)
            calls = msg.get("tool_calls") or []  # tool calls in this turn
            stopped = bool(ids) and ids[-1] == renderer.eos  # the turn ended normally
            if not calls or turn == max_turns:  # a final answer (or out of turns): episode over
                e["done"], e["truncated"] = True, not stopped
                continue
            results = []  # tool messages
            for c in calls:
                f = c.get("function", c)  # {"name", "arguments"}
                e["calls"] += 1
                try:
                    out = getattr(e["env"], f["name"])(**f["arguments"]) if f["name"] in renderer.names else {"error": f"Tool {f['name']} not found."}
                except Exception as ex:  # bad arguments: the model sees the error, as in TRL
                    out = {"error": str(ex)}
                results.append({"role": "tool", "name": f["name"], "content": str(out)})
            suf = renderer.suffix_ids(results)  # tool results + next assistant header
            if len(e["completion_ids"]) + len(suf) > max_completion_length:  # TRL drops it and ends the episode
                e["done"], e["truncated"] = True, True
                continue
            e["completion_ids"] += suf  # environment tokens
            e["tool_mask"] += [0] * len(suf)  # not trained on
            e["messages"] += results
    for e in eps:
        env = e.pop("env")
        e["queries"], e["hit"], e["result_words"] = env.queries, env.hit, env.result_words  # diagnostics
    return eps
