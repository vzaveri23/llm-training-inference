# 0003: Fine-tuning method — LoRA

> Update (see [0008](0008-capstone-incident-root-cause-analyzer.md)): the capstone task is now an incident root-cause analyzer, not a puzzle solver. The reasoning below still holds; read "puzzle" as "the capstone task".

## Context
Needed to adapt the base model to the puzzle task (teach it a step-by-step solving style) without full-parameter retraining, which is overkill in both memory and compute for a narrow, single-task adaptation.

## Options considered
- **Full fine-tuning** — updates every parameter; the highest theoretical quality ceiling. But: needs roughly 4x+ the model's weight memory just for optimizer state (Adam's momentum + variance, in fp32), far more compute/time, and risks catastrophic forgetting of general ability for a change this narrow.
- **Prompt/prefix tuning** — extremely cheap, minimal memory footprint. But: too low a ceiling to teach a genuinely new behavior (structured, step-by-step puzzle solving) rather than just nudging style.
- **QLoRA** (LoRA on a 4-bit-quantized base) — even lower memory, useful for fitting bigger models on smaller GPUs. But: adds quantization noise and extra complexity we don't need, since the 1.7B base already fits comfortably in bf16 with room to spare.
- **LoRA (bf16 base)** *(chosen)* — freezes the base weights, adds small trainable low-rank matrices alongside the existing attention projections. Recovers most of full fine-tuning's quality at a small fraction of the trainable parameters and memory.

## Decision
LoRA on the bf16 base model (no quantization).

## Why
Our 24GB GPU comfortably holds the bf16 base weights, LoRA adapters, and GRPO's rollout memory together without needing 4-bit quantization's added complexity and accuracy cost. LoRA also keeps the trained adapter small and easy to inspect/swap/merge — which matters directly for comparing rank choices (a planned follow-up exercise: rank 8 vs. 64) and for the later merge-and-quantize step before serving.

## Trade-offs accepted
Lower ceiling than full fine-tuning on tasks that require a large representational shift in the model — acceptable here because the task is narrow (one puzzle family), not a broad capability change, which is exactly the regime LoRA is designed for.
