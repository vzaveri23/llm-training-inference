# LLM Training & Inference Roadmap — Work Log

Centralized repo for everything produced while working through my self-paced
[LLM Training & Serving Roadmap](https://claude.ai/code/artifact/25c99dbd-7c0e-467f-943d-d94405e6d671):
GPU setup, model fine-tuning, RL (GRPO), evaluation, quantization, serving
benchmarks, and the capstone transaction enrichment model.

## Structure

```
decisions/              Trade-off write-ups for every architecture/tech choice (see below)
notebooks/              Jupyter notebooks
phase1-foundations/     Attention, GPU memory/hardware fundamentals (Stages 1-4)
phase2-finetune/        Transaction generator, Spark data generation, SFT + LoRA
phase3-rl-packaging/    GRPO, evaluation, merge/quantize
phase4-inference/       KV cache, vLLM, Kafka streaming inference
phase5-scaleout/        Wrap-up, write-up
scripts/                Standalone reusable scripts (calculators, reward functions, eval harness configs)
results/                Benchmark outputs, plots, logs, W&B run links
```

The roadmap moved from a fixed day-by-day plan to a self-paced, stage-based
one; folder names are kept as the original phase buckets, but what lands in
each is driven by the [roadmap doc](https://claude.ai/code/artifact/25c99dbd-7c0e-467f-943d-d94405e6d671)'s
current stage list, not a day count.

## Decision log

Every meaningful architecture/technology choice (GPU platform, base model,
fine-tuning method, RL algorithm, serving engine, Spark vs. plain Python,
Kafka vs. alternatives, ...) is written up in **[`decisions/`](decisions/)**:
what was considered, the real trade-offs, and why that option won. The goal
is that any choice in this repo is one I can actually defend, not just one
that happened to work.

## Capstone project

A small open model (`Qwen/Qwen3-1.7B`) fine-tuned via LoRA SFT and then GRPO
reinforcement learning to turn raw card transaction strings (`SQ *BLUE BOTTLE`,
`AMZN Mktp NL`) into a merchant and category, and to answer "unknown" when a
string carries no real signal. We generate every string from a known merchant
with realistic messiness, so the truth is known and the reward is computed by
code (merchant and category match, credit for a correct "unknown", a penalty
for a confident wrong answer). Why this project:
[decision 0010](decisions/0010-capstone-transaction-enrichment.md).
Cost estimate: [decision 0009](decisions/0009-cost-budget.md).
Pipeline and results tracked across `phase2-finetune/`, `phase3-rl-packaging/`,
and `results/`.

## Syncing from the Runpod Pod

Notebooks and scripts are authored on a rented GPU Pod. To get them in here:

```bash
# one-time, on the Pod
git clone https://github.com/vzaveri23/llm-training-inference.git
cd llm-training-inference

# after each work session
git add notebooks/ scripts/ results/ phase*/ decisions/
git commit -m "stage N: <what you did>"
git push
```

(`git` ships on the default Runpod PyTorch template; if missing,
`apt-get update && apt-get install -y git`.)

Note: `git clone` directly onto the `/workspace` network volume can fail with
a `chmod ... Operation not permitted` error on some Runpod volume types (the
filesystem doesn't support changing file permissions). If that happens,
either clone into the pod's local (non-volume) disk instead, or fetch
individual files with `curl -O https://raw.githubusercontent.com/vzaveri23/llm-training-inference/main/<path>`.
