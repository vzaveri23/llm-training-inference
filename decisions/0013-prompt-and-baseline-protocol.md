# 0013: Prompt format and baseline protocol

Status: accepted (2026-12-05)

## Decision
- One shared prompt (`phase2-finetune/prompt.py`): a system message that lists the
  categories and the JSON answer shape, and the raw transaction string as the user message.
- Zero-shot (no worked examples in the prompt).
- Qwen3 thinking mode OFF (`enable_thinking=False`).
- Greedy decoding (no sampling), max 64 new tokens.
- The baseline scores 400 fixed rows from each of `test_seen` and `test_unseen`; the same
  rows are reused for base, SFT, GRPO and FP8 so the comparison table is apples to apples.

## Options and trade-offs
| Choice | Picked | Alternative | Why |
|---|---|---|---|
| Examples in prompt | Zero-shot | Few-shot (3-5 examples) | Few-shot would make the base model look better and shrink the visible gain from training, but it also makes every request longer (slower, costlier serving). Zero-shot is the honest "before" for a model we plan to train. Few-shot can be added later as an extra row. |
| Thinking | Off | On | The task is lookup/pattern recognition, not reasoning. Thinking burns hundreds of tokens per row (cost, latency) and GRPO would have to learn through long outputs. |
| Decoding | Greedy | Sampling | Deterministic scores. GRPO needs sampling during training, but evaluation should be repeatable. |
| Prompt shared across stages | One file | Per-script prompts | A model trained on one prompt and tested on another gives misleading results. |

## Known limits
- Zero-shot may overstate the gain from SFT versus a well-prompted base model. Mitigation: add a few-shot row to the final table.
- 400 rows per split gives roughly +/-5 points of noise on a rate near 50%. Fine for "is there room to improve"; the final table will use all test rows.
