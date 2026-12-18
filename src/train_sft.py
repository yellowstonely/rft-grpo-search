"""Supervised fine-tuning on agent episodes with TRL's SFTTrainer (assistant tokens only).

Rejection-sampling fine-tuning (RFT): train on the model's own correct episodes (rft_sample.py output).

    python3 src/train_sft.py --model Qwen/Qwen3-1.7B --data runs/rft_data/rft.jsonl --out runs/rft_s1 --seed 1
Each data row: {"messages": [...], "tools": [...]}. Tool results and prompts are masked: assistant_only_loss=True
makes TRL swap in Qwen3's training template, whose {% generation %} tags mark the assistant's tokens.
"""
import argparse  # flags
import json  # rows
import os  # paths

import torch  # device check
from datasets import Dataset  # TRL input
from peft import LoraConfig  # LoRA adapters
from trl import SFTConfig, SFTTrainer  # the trainer

p = argparse.ArgumentParser()  # flags
p.add_argument("--model", required=True)  # start model (hub name or folder)
p.add_argument("--data", required=True)  # jsonl of {"messages", "tools"}
p.add_argument("--out", required=True)  # output folder; the merged model goes to <out>/merged (or <out> with --full)
p.add_argument("--epochs", type=float, default=2)  # passes over the data
p.add_argument("--lr", type=float, default=1e-4)  # LoRA learning rate (full fine-tuning of the tiny model: 1e-3)
p.add_argument("--batch", type=int, default=8)  # episodes per optimizer step (micro x accumulation)
p.add_argument("--micro", type=int, default=4)  # episodes per forward/backward pass
p.add_argument("--max-len", type=int, default=4096)  # longest episode in tokens
p.add_argument("--full", action="store_true")  # full fine-tuning instead of LoRA
p.add_argument("--cpu", action="store_true")  # CPU run (tiny model)
p.add_argument("--seed", type=int, default=0)  # data order and LoRA init
args = p.parse_args()

if not args.cpu:
    assert torch.cuda.is_available(), "CUDA not available"  # GPU runs must be on the GPU
rows = [json.loads(l) for l in open(args.data)]  # episodes


def args_as_text(messages):
    """Tool-call arguments as JSON strings. Arrow (datasets) stores a column of dicts as one struct type, so
    {"query": ...} and {"doc_id": ...} would both become {"query": ..., "doc_id": ...} with None filled in, and the
    template would render `"doc_id": null` into every search call. A string is rendered exactly as written."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"],
                                "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


for r in rows:
    r["messages"] = args_as_text(r["messages"])
ds = Dataset.from_list([{"messages": r["messages"], "tools": r["tools"],
                         "chat_template_kwargs": {"enable_thinking": False}} for r in rows])  # TRL reads all three columns; thinking off as in sampling
print("episodes:", len(ds))
cfg = SFTConfig(
    output_dir=args.out,  # checkpoints
    num_train_epochs=args.epochs,  # passes
    learning_rate=args.lr,  # step size
    lr_scheduler_type="cosine", warmup_steps=0.03,  # standard SFT schedule (a float below 1 is a fraction of the steps)
    per_device_train_batch_size=args.micro, gradient_accumulation_steps=args.batch // args.micro,  # batch
    max_length=args.max_len,  # cut longer episodes (none should be)
    assistant_only_loss=True,  # loss on the model's own turns only: no prompt, no tool results
    bf16=not args.cpu, use_cpu=args.cpu,  # precision and device
    gradient_checkpointing=not args.cpu,  # memory on the GPU
    logging_steps=10, report_to="none", save_strategy="no", seed=args.seed,  # logging
)
lora = None if args.full else LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM")  # as in the GRPO hands-on
model_kw = {} if args.cpu else {"dtype": torch.bfloat16}  # bf16 weights on the GPU
cfg.model_init_kwargs = model_kw  # TRL loads the model
trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=ds, peft_config=lora)  # the trainer
trainer.train()  # run
model = trainer.model.merge_and_unload() if lora else trainer.model  # fold LoRA in
dest = args.out if args.full else os.path.join(args.out, "merged")  # where eval and GRPO will load it from
model.save_pretrained(dest)  # weights
trainer.processing_class.save_pretrained(dest)  # tokenizer (with the original chat template)
json.dump(trainer.state.log_history, open(os.path.join(args.out, "sft_log.json"), "w"), indent=1)  # losses
json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)  # settings
print("saved to", dest)
