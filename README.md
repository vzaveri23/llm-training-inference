# LLM Training & Inference Roadmap — Work Log

Centralized repo for everything produced while working through my self-paced
[LLM Training & Serving Roadmap](https://claude.ai/code/artifact/25c99dbd-7c0e-467f-943d-d94405e6d671):
GPU setup, model fine-tuning, RL (GRPO), evaluation, quantization, serving
benchmarks, and the capstone puzzle-solving project.

## Structure

```
notebooks/              Jupyter notebooks (named <phaseN>-<dayNN>-<topic>.ipynb)
phase1-foundations/      Days 1-8: tokenization, attention, GPUs/roofline, scaling laws, parallelism
phase2-finetune/         Days 9-13: SFT + LoRA on the capstone puzzle task
phase3-rl-packaging/     Days 14-19: GRPO, evaluation, merge/quantize
phase4-inference/        Days 20-30: KV cache, vLLM, SGLang, TensorRT-LLM, benchmarking
phase5-scaleout/         Days 31-35: Modal, llm-d, dashboards/cost, final write-up
scripts/                 Standalone reusable scripts (calculators, reward functions, eval harness configs)
results/                 Benchmark outputs, plots, logs, W&B run links
```

Each phase folder's own README (added as I go) links back to the specific
day(s) in the roadmap doc and lists what landed there.

## Capstone project

A small open model (`Qwen/Qwen3-1.7B` by default) fine-tuned via LoRA SFT and
then GRPO reinforcement learning into a puzzle-solving specialist
(Countdown/Sudoku/logic-grid style tasks with a programmatic reward).
Pipeline and results tracked across `phase2-finetune/`, `phase3-rl-packaging/`,
and `results/`.

## Syncing from the Runpod Pod

Notebooks and scripts are authored on a rented GPU Pod. To get them in here:

```bash
# one-time, on the Pod
git clone https://github.com/vzaveri23/llm-training-inference.git
cd llm-training-inference-roadmap

# after each work session
git add notebooks/ scripts/ results/ phase*/
git commit -m "day N: <what you did>"
git push
```

(`git` ships on the default Runpod PyTorch template; if missing,
`apt-get update && apt-get install -y git`.)
