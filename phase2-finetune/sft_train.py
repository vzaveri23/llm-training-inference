"""
LoRA supervised fine-tuning of Qwen3-1.7B on the transaction-enrichment data.

    # 1. timing run (about 2 minutes): measures speed and memory, saves nothing
    python3 sft_train.py --max-steps 20

    # 2. the real run (1 epoch over train.jsonl); run it detached with nohup
    python3 sft_train.py

The training loop is written out by hand (no Trainer class) so every step is visible:
    forward -> loss on answer tokens -> backward -> optimizer step.
Only the small LoRA matrices are trained; the Qwen weights stay frozen.
See decisions/0015 for the settings and why.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from sft_data import IGNORE, build_example, load_jsonl, pad_batch


def to_tensors(examples, pad_id, device):
    ids, labels, mask = pad_batch(examples, pad_id)
    return (torch.tensor(ids, device=device), torch.tensor(labels, device=device),
            torch.tensor(mask, device=device))


def answer_loss(model, ids, labels, mask):
    """Average cross-entropy over answer tokens only (labels == -100 are skipped).
    The model at position t predicts token t+1, so logits and labels are shifted by one."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    keep = shift_labels != IGNORE
    return F.cross_entropy(shift_logits[keep].float(), shift_labels[keep])


@torch.no_grad()
def validate(model, val, pad_id, batch_size, device):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(val), batch_size):
        ids, labels, mask = to_tensors(val[i:i + batch_size], pad_id, device)
        total += answer_loss(model, ids, labels, mask).item()
        n += 1
    model.train()
    return total / n


def lr_at(step, total, peak, warmup):
    """Linear warmup, then cosine decay to 10% of the peak learning rate."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="adapters/sft-v1")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per optimizer step")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val-rows", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=0, help="timing run: stop after N optimizer steps, save nothing")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda"

    tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id

    # ---- data ----
    def prep(path, limit=None):
        rows = load_jsonl(path)[:limit]
        exs = [build_example(tok, r, end_id) for r in rows]
        dropped = sum(e is None for e in exs)
        return [e for e in exs if e is not None], dropped

    train, d1 = prep(a.train)
    val, d2 = prep(a.val, a.val_rows)
    print(f"train {len(train)} examples ({d1} too long, dropped), val {len(val)} ({d2} dropped)", flush=True)

    # show exactly what is scored on one example (catches masking bugs by eye)
    e = train[0]
    n_prompt = sum(1 for x in e["labels"] if x == IGNORE)
    print("PROMPT (not scored), tail:", repr(tok.decode(e["input_ids"][:n_prompt])[-80:]))
    print("ANSWER (scored):         ", repr(tok.decode(e["input_ids"][n_prompt:])), flush=True)

    # ---- model: frozen Qwen + small trainable LoRA matrices ----
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map=device)
    lora = LoraConfig(
        r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    eff_batch = a.micro_batch * a.accum
    steps_per_epoch = len(train) // eff_batch
    total_steps = steps_per_epoch * a.epochs
    stop_at = a.max_steps or total_steps
    print(f"effective batch {eff_batch}, {steps_per_epoch} steps/epoch, {total_steps} total steps", flush=True)

    log = []
    step, t0, tokens_seen, run_loss, run_n = 0, time.time(), 0, 0.0, 0
    for epoch in range(a.epochs):
        order = list(range(len(train)))
        random.Random(a.seed + epoch).shuffle(order)
        for s in range(steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, a.lr, a.warmup)
            batch_idx = order[s * eff_batch:(s + 1) * eff_batch]

            for m in range(a.accum):                          # gradient accumulation
                micro = [train[i] for i in batch_idx[m * a.micro_batch:(m + 1) * a.micro_batch]]
                ids, labels, mask = to_tensors(micro, pad_id, device)
                loss = answer_loss(model, ids, labels, mask) / a.accum   # forward
                loss.backward()                                           # backward
                run_loss += loss.item()
                tokens_seen += int(mask.sum())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()                                                    # update LoRA weights
            opt.zero_grad(set_to_none=True)
            step += 1
            run_n += 1

            if step % 10 == 0 or step == stop_at:
                el = time.time() - t0
                print(f"step {step}/{total_steps}  loss {run_loss / run_n:.4f}  lr {opt.param_groups[0]['lr']:.2e}  "
                      f"{tokens_seen / el:,.0f} tok/s  {el:.0f}s", flush=True)
                log.append({"step": step, "train_loss": run_loss / run_n, "elapsed_s": el})
                run_loss, run_n = 0.0, 0

            if not a.max_steps and (step % a.eval_every == 0):
                vl = validate(model, val, pad_id, 32, device)
                print(f"   >>> step {step}  VAL loss {vl:.4f}", flush=True)
                log.append({"step": step, "val_loss": vl})
                model.save_pretrained(a.out)                  # checkpoint: survives a lost pod

            if step >= stop_at:
                break
        if step >= stop_at:
            break

    el = time.time() - t0
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    if a.max_steps:
        per_step = el / step
        print(f"TIMING RUN: {per_step:.2f} s/step -> full epoch ({total_steps} steps) about "
              f"{per_step * total_steps / 60:.0f} min, about ${per_step * total_steps / 3600 * 0.69:.2f} at $0.69/h")
        return

    vl = validate(model, val, pad_id, 32, device)
    print(f"final VAL loss {vl:.4f}, total time {el / 60:.1f} min", flush=True)
    log.append({"step": step, "val_loss": vl, "final": True})
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump({"args": vars(a), "log": log}, f, indent=1)
    print("saved adapter to", a.out)


if __name__ == "__main__":
    main()
