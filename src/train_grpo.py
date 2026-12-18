"""Multi-turn GRPO for the search agent with TRL's GRPOTrainer and `environment_factory` (TRL 1.19).

TRL runs the tool loop: the model writes a <tool_call> to `search`, TRL calls SearchEnv.search, appends the
passages as tokens (masked from the loss), and lets the model continue until it answers or the token budget
`max_completion_length` (shared by its own turns AND the search results) runs out.

    flock /tmp/gpu.lock python3 src/train_grpo.py --run grpo_rft_s1 --model runs/rft_s1/merged \
        --filter runs/rates_rft_s1/pass_rates.jsonl --seed 1

The recipe is the one that worked in the agentic RL hands-on (from RFT, fresh-question pass-rate filter,
lr 5e-6, beta 0.01, G = 16, 0/1 exact-match reward, early stop once > 90% of groups carry no signal 5 steps
running), unchanged, so the GRPO-from-start arm differs only in where it starts and which questions pass its filter.
"""
import argparse  # flags
import json  # logs
import os  # paths
import time  # step timing

import torch  # device checks
from datasets import Dataset  # TRL input
from peft import LoraConfig  # LoRA
from transformers import TrainerCallback  # per-step hooks
from trl import GRPOConfig, GRPOTrainer  # the trainer

from common import read_jsonl, with_prompt  # data
from env import SearchEnv  # the environment
from reward import correct_reward, extract_answer, final_text  # 0/1 exact match

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)  # output folder runs/<run>
p.add_argument("--model", required=True)  # start model
p.add_argument("--filter", required=True)  # pass_rates.jsonl from rft_sample.py (of THIS start model): keep 0 < rate < 1
p.add_argument("--steps", type=int, default=150)  # rollout batches
p.add_argument("--prompts", type=int, default=4)  # questions per step
p.add_argument("--G", type=int, default=16)  # episodes per question
p.add_argument("--updates", type=int, default=2)  # optimizer steps per rollout batch
p.add_argument("--micro", type=int, default=4)  # episodes per forward/backward pass
p.add_argument("--budget", type=int, default=3072)  # max_completion_length (model turns + search results)
p.add_argument("--lr", type=float, default=5e-6)  # LoRA learning rate
p.add_argument("--beta", type=float, default=0.01)  # KL penalty to the start model
p.add_argument("--max-calls", type=int, default=4)  # searches per episode
p.add_argument("--max-turns", type=int, default=8)  # tool-calling turns per episode
p.add_argument("--lora-r", type=int, default=32)  # LoRA rank
p.add_argument("--early-stop", type=int, default=5)  # stop after this many steps in a row with > 90% no-signal groups (0 = off)
p.add_argument("--vllm-mem", type=float, default=0.35)  # vLLM's share of GPU memory
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

assert torch.cuda.is_available(), "CUDA not available"  # GPU runs must be on the GPU
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
SearchEnv.max_calls = args.max_calls  # same limit as eval
out = os.path.join("runs", args.run)
os.makedirs(out, exist_ok=True)
json.dump(vars(args), open(os.path.join(out, "args.json"), "w"), indent=1)  # remember the settings

rates = {r["id"]: r["pass_rate"] for r in read_jsonl(args.filter)}  # measured pass rates of the start model
rows = [r for r in read_jsonl("data/train.jsonl") if 0 < rates.get(r["id"], -1) < 1]  # mixed questions only
rows = with_prompt(rows)
print("training questions (0 < pass rate < 1):", len(rows))
assert len(rows) >= args.prompts, "too few mixed questions: sample more with rft_sample.py --n"
need = args.steps * args.prompts
if len(rows) < need:
    print(f"note: {len(rows)} questions for {need} prompts: some questions repeat")
train = Dataset.from_list([{"prompt": r["prompt"], "golden_answers": r["golden_answers"], "id": r["id"]} for r in rows])

no_signal = []  # share of groups with no signal, per step


def exact_match(completions, golden_answers, environments, log_metric, **kw):
    """The 0/1 reward, plus the diagnostics the reward alone cannot show."""
    r = correct_reward(completions, golden_answers)
    n = len(r)
    eos = trainer.processing_class.eos_token_id  # <|im_end|>
    cut = [not ids or ids[-1] != eos or extract_answer(final_text(c)) is None
           for ids, c in zip(kw["completion_ids"], completions)]  # no answer: budget, turns or format
    log_metric("diag/correct", sum(r) / n)
    log_metric("diag/no_answer", sum(cut) / n)
    log_metric("diag/searches", sum(e.calls for e in environments) / n)
    log_metric("diag/retrieval_hit", sum(e.hit for e in environments) / n)  # a gold answer appeared in a passage
    log_metric("diag/result_words", sum(e.result_words for e in environments) / n)
    groups = [r[i:i + args.G] for i in range(0, n, args.G)]  # one group per question
    no_signal.append(sum(min(g) == max(g) for g in groups) / len(groups))
    return r


per_step = args.prompts * args.G  # episodes per rollout batch
assert per_step % args.micro == 0 and (per_step // args.micro) % args.updates == 0, "batch sizes must divide"
spg = per_step // args.micro  # micro-batches per rollout batch
config = GRPOConfig(
    output_dir=out,
    max_steps=args.steps * args.updates,  # TRL counts optimizer steps
    num_generations=args.G,
    per_device_train_batch_size=args.micro,
    steps_per_generation=spg,
    gradient_accumulation_steps=spg // args.updates,  # so each rollout batch gives `updates` optimizer steps
    max_completion_length=args.budget,
    max_tool_calling_iterations=args.max_turns,
    chat_template_kwargs={"enable_thinking": False},  # Qwen3 without thinking
    temperature=1.0,
    learning_rate=args.lr, adam_beta2=0.99, lr_scheduler_type="constant", warmup_steps=0, max_grad_norm=1.0,
    beta=args.beta,
    scale_rewards="group", loss_type="dapo",  # group std scaling; token mean over the batch
    epsilon=0.2, epsilon_high=0.28,  # clip range
    mask_truncated_completions=False,  # cut-off episodes stay in the loss with reward 0
    bf16=True, gradient_checkpointing=True,
    logging_steps=1, log_completions=False, report_to="none", save_strategy="no", seed=args.seed,
    use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_mem,
    vllm_max_model_length=args.budget + 1024,  # prompt + completion
    model_init_kwargs={"dtype": torch.bfloat16},
)
lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules="all-linear", task_type="CAUSAL_LM")


class Hooks(TrainerCallback):
    """Seconds per step, GPU memory, and the early stop."""

    def on_train_begin(self, a, state, control, model=None, **kw):
        self.t = time.time()

    def on_log(self, a, state, control, logs=None, **kw):
        logs["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        logs["seconds"] = round(time.time() - self.t, 1)
        if no_signal:
            logs["diag/no_signal_groups"] = no_signal[-1]
        self.t = time.time()
        k = args.early_stop
        if k and len(no_signal) >= k and all(x > 0.9 for x in no_signal[-k:]):
            print(f"early stop: > 90% of groups without signal for {k} steps", flush=True)
            control.should_training_stop = True


trainer = GRPOTrainer(model=args.model, reward_funcs=[exact_match], args=config, train_dataset=train,
                      peft_config=lora, environment_factory=SearchEnv, callbacks=[Hooks()])
trainer.train()
json.dump(trainer.state.log_history, open(os.path.join(out, "log.json"), "w"), indent=1)  # every metric per step
merged = trainer.model.merge_and_unload()  # fold LoRA in
merged.save_pretrained(os.path.join(out, "merged"))
trainer.processing_class.save_pretrained(os.path.join(out, "merged"))
print("saved to", out)
