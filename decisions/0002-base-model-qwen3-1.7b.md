# 0002: Base model — Qwen3-1.7B

> Update (see [0008](0008-capstone-incident-root-cause-analyzer.md)): the capstone task is now an incident root-cause analyzer, not a puzzle solver. The reasoning below still holds; read "puzzle task" as "the capstone task".

## Context
Needed a small open-weights model to fine-tune end to end on a single affordable GPU, with a license that allows freely redistributing the fine-tuned result, and a modern-enough architecture that what we learn generalizes to current production models.

## Options considered
- **Llama 3.2 1B/3B** — strong ecosystem and tooling support. But: gated download (requires accepting Meta's license through a form) and the license carries some redistribution/usage restrictions worth avoiding for a model we want to push publicly.
- **Gemma 2 2B** — good quality for size, Google-backed. But: its license has some usage restrictions, and at the time of choosing, somewhat less mature third-party tooling support (TRL/Unsloth/vLLM day-one coverage) than Qwen's ecosystem.
- **A larger model (7B+)** — materially better raw capability. But: doesn't comfortably fit a 16-24GB consumer-class card alongside LoRA optimizer state and GRPO rollout memory, and training/RL iteration time goes up a lot — bad fit for fast, cheap iteration on a side project.
- **Qwen3-1.7B** *(chosen)* — Apache 2.0 license, ungated instant download, modern architecture (grouped-query attention, strong tokenizer), good benchmark performance for its size, broad day-one support across TRL/Unsloth/vLLM.

## Decision
`Qwen/Qwen3-1.7B`.

## Why
The Apache 2.0 license removes any friction around pushing the fine-tuned checkpoint publicly to Hugging Face — directly useful for a resume/portfolio project where "here's a public link to the model" matters. The size fits comfortably in bf16 on a 24GB GPU with real headroom for LoRA adapters and GRPO's multiple-completions-per-prompt memory overhead. Because it's a current-generation architecture (not a legacy design), the attention/GQA mechanics studied in Stage 3-4 map directly onto what the model actually does, rather than onto an outdated reference implementation.

## Trade-offs accepted
Smaller models have a lower ceiling on reasoning-heavy tasks than larger ones — directly relevant to the puzzle capstone, which is why the puzzle task is deliberately chosen so the base model scores roughly 10-40% before training: enough headroom to clearly demonstrate SFT/GRPO improvement despite the model's small size.
