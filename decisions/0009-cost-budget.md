# 0009: Cost budget and where the money goes

Status: **estimate, written before Stage 5.** Revised Dec 3 after the project changed to transaction enrichment (0010): inputs are short strings instead of long logs, so SFT should cost less. The $25 budget stays until we have measured numbers. Replace estimates with measured numbers as each stage finishes (table at the bottom).

## Context
We want to know the end-to-end cost of the capstone before spending it, and decide what to do if an assumption turns out wrong.

## Known prices and balances (checked Nov 30, 2026)
- **Runpod L4 pod:** $0.69/hour while running (from the pod's own billing field, Secure Cloud, EU-RO-1).
- **Runpod account:** prepaid, balance about $2.87, which is only about 4 hours of GPU time. It needs a top-up before Stage 5 training.
- **Runpod volume:** `/workspace` is a global volume. Earlier lookup: first 100 GB free, then about $0.09/GB/month. Expected usage (models, checkpoints, datasets) is well under 100 GB.
- **Databricks:** Community Edition has been retired and replaced by **Free Edition** — $0, but serverless-only (no custom clusters, no GPU), quota-limited (compute shuts down for the day if exceeded), and outbound internet is restricted to a list of trusted domains.
- **Kafka (Redpanda/Docker on the Pod), Hugging Face Hub, Weights & Biases personal tier:** $0.

## GPU hours by stage (L4, estimates)
| Stage | What runs | Hours (low-high) |
|---|---|---|
| 5 — dataset | Simulator + Spark job on Databricks (no GPU) | 0 |
| 5 — LoRA SFT | A few thousand to tens of thousands of short examples, ~2 epochs | 1-3 |
| 6 — GRPO | Many sampled completions per prompt; slowest and least certain | 5-10 |
| 7 — eval, merge, FP8 | Score 3 checkpoints, merge, quantize, re-score | 1-2 |
| 8 — vLLM serve + benchmarks | Serve both models, run sweeps | 1-2 |
| 9 — Kafka pipeline | Run end to end | 1 |
| Debugging and idle overhead | About 30% on top | 3-5 |
| **Total** | | **about 12-24 hours** |

At $0.69/hour that is **roughly $8-17**. Plan to budget **$25** for a safety margin, and top up the Runpod balance by about that amount.

## Options considered
- **Stay on the L4 (chosen).** Cheapest per hour, 24 GB is enough for a 1.7B model with LoRA. Risk: GRPO may be slow, and long log inputs push memory.
- **Rent a bigger GPU only for GRPO.** Faster per run, but a higher hourly rate; it can come out cheaper in total if it cuts hours a lot. Decide with a measured number: run the 10-20 step dry run on the L4 first and extrapolate the full run.
- **Cut cost by shrinking the project** (fewer examples, shorter logs, fewer GRPO steps). Available as a fallback; the dry run tells us whether we need it.

## Decision
Start on the L4, measure the first stages, and revisit GPU choice before the full GRPO run using the dry-run timing, not a guess.

## Trade-offs accepted
- These are estimates with a wide range, mostly from GRPO. The range narrows once SFT and the GRPO dry run are timed.
- Free Edition's limits (no GPU, quota, restricted internet) mean the Databricks step is dataset generation only, and moving the finished dataset to the Pod may need a manual download/upload.
- Pods that are stopped can lose their GPU slot; migration worked last time, but it's a real, free-of-charge-but-annoying risk.

## Actual spend log (fill in as we go)
| Stage | Estimated hours | Actual hours | Actual cost | Notes |
|---|---|---|---|---|
| 4 (memory test) | n/a | not tracked | not tracked | |
| 5 baseline | n/a | about 0.2 | about $0.15 | Dec 5: model download, 800 replies in 23 s |
| 5 SFT | 2-4 | about 0.9 (pod session) | about $0.61 | Dec 14: balance $27.76 -> $27.18 before stop. Setup, timing run, 600 training steps (about 15 min of compute), three ~5 min startup/validation stalls, scoring. Measured speed 1.5 s/step; a full 1,706-step epoch would be about 45 min of compute plus stalls |
| 6 GRPO | 5-10 | | | |
| 7 | 1-2 | | | |
| 8 | 1-2 | | | |
| 9 | 1 | | | |
