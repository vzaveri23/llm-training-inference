# Decision log

Every meaningful architecture/technology choice in this project gets a short write-up here: what we considered, the trade-offs, and why we picked what we picked. The point is that any choice in this repo should be something you can defend in an interview — not just something that happens to work.

**Format:** `NNNN-short-title.md`, each with:
- **Context** — the question we were actually answering
- **Options considered** — the realistic alternatives, with their real pros/cons
- **Decision** — what we picked
- **Why** — the specific reasons that tipped it, given our constraints and goal
- **Trade-offs accepted** — what we're consciously giving up

New entries get added as we make new calls through the project. None of these are locked in forever — if a later stage proves one wrong, we add a new entry explaining the change rather than quietly editing the old one (same spirit as an engineering team's own decision log).

## Index

| # | Decision | Stage |
|---|---|---|
| [0001](0001-gpu-platform-runpod.md) | GPU rental platform: Runpod | Setup |
| [0002](0002-base-model-qwen3-1.7b.md) | Base model: Qwen3-1.7B | Setup |
| [0003](0003-finetuning-method-lora.md) | Fine-tuning method: LoRA | Stage 5 |
| [0004](0004-rl-method-grpo.md) | RL method: GRPO | Stage 6 |
| [0005](0005-serving-engine-vllm.md) | Serving engine: vLLM | Stage 8 |
| [0006](0006-data-processing-spark-databricks.md) | Data processing: PySpark on Databricks | Stage 5 |
| [0007](0007-streaming-kafka.md) | Streaming layer: Kafka | Stage 9 |
| [0008](0008-capstone-incident-root-cause-analyzer.md) | Capstone: incident root-cause analyzer (superseded by 0010) | Stage 5 onward |
| [0009](0009-cost-budget.md) | Cost budget | All |
| [0010](0010-capstone-transaction-enrichment.md) | Capstone: transaction enrichment | Stage 5 onward |
| [0011](0011-category-taxonomy.md) | Category taxonomy | Stage 5 |
| [0012](0012-reward-function.md) | Reward function: three-way score, tunable penalty | Stage 5-6 |
| [0013](0013-prompt-and-baseline-protocol.md) | Prompt format and baseline protocol | Stage 5 |
| [0014](0014-spark-data-job.md) | Spark data job: shards, leakage guard, outputs | Stage 5 |
| [0015](0015-sft-setup.md) | SFT setup: LoRA settings, hand-written loop, answer-only loss | Stage 5 |
