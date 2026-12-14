# 0015: SFT setup (LoRA, hand-written loop, answer-only loss)

Status: accepted (2026-12-13). Builds on 0003 (LoRA, bf16 base), 0013 (prompt), 0014 (data).

## What we do
Train LoRA adapters on frozen Qwen3-1.7B using `train.jsonl` (54,611 rows), 1 epoch, monitored on `val.jsonl` (first 1,000 rows). Code: `sft_data.py` (rows -> tokens), `sft_train.py` (the loop).

## Choices and trade-offs
| Choice | Picked | Alternative | Why / cost |
|---|---|---|---|
| Training loop | Hand-written loop with `peft` | TRL `SFTTrainer` / HF `Trainer` | The loop (forward, loss, backward, step) is about 20 visible lines, which is the point of the project: you can explain every line. `Trainer` classes hide it and their arguments change between library versions (the pod has transformers 5.x, which is new). Cost: no built-in resume, logging, or multi-GPU; we do not need them at this size. |
| Which layers get LoRA | All attention and MLP projections (q,k,v,o,gate,up,down) | Attention only (q,v) as in the original LoRA paper | More trainable capacity for a task that teaches new label conventions; ~17M trainable parameters (about 1% of the model). Cost: a larger adapter file and a bit more compute than q,v only. |
| Rank / alpha / dropout | r=16, alpha=32, dropout 0.05 | r=8 or r=64 | Common starting defaults, **not tuned**. The planned rank 8 vs 64 comparison (0003) can test sensitivity later if time allows. |
| Learning rate | 2e-4, 50-step warmup, cosine decay to 10% | 1e-4 or 5e-4 | LoRA tolerates a much higher rate than full fine-tuning; 2e-4 is the usual default. Not tuned. We watch val loss; if it diverges or stalls we rerun lower. |
| Loss | Answer tokens only (prompt masked with -100) | Loss on the whole sequence | The prompt is identical every time and always given at test time; scoring it wastes the gradient on memorizing instructions. |
| End-of-turn token in the target | Yes (`<|im_end|>`) | Omit | Without it the model never learns to stop after the JSON and the baseline's parser sees trailing text. |
| Batch | 16 x 2 accumulation = 32 per update | 32 at once | Same math, but the 152k-token vocabulary makes the logits large; 16 fits comfortably on the 23 GB L4. |
| Epochs | 1 | 2-3 | 54k examples of a narrow task; more epochs risk memorizing the generator's patterns. Val loss tells us if 1 is too few. |
| Precision | bf16 base, fp32 LoRA weights, bf16 autocast | full fp32 | Matches the memory math from Stage 4; small trainable part kept in fp32 for stable updates. |

## Known risks
- The model may learn quirks of my generator (limited cities, prefixes). Mitigation: the `test_unseen` split and a planned small hand-written realistic test set.
- Hyperparameters are defaults, not tuned.
- No resume: an interrupted run restarts (adapter checkpoints are saved every 200 steps, so we can at least evaluate a partial run).
- Estimated 30-60 minutes and $0.35-0.70 for the full run; the timing run (`--max-steps 20`) replaces this with a measured number.

## How we will know it worked
Run `baseline_eval.py --adapter adapters/sft-v1` on the same 800 rows and compare with the baseline table (test_seen reward 0.27, test_unseen 0.13 at lambda=1).
