# 0008: Capstone project — incident root-cause analyzer (SUPERSEDED by 0010)

> Superseded by [0010](0010-capstone-transaction-enrichment.md): the project changed to transaction enrichment for a stronger customer-facing story. Kept for the record, not edited otherwise.

## Context
The original capstone was a puzzle solver (Countdown/Sudoku/logic grid). It teaches the right concepts, but the result isn't something anyone would use or deploy. The goal changed to: keep the exact same concepts (Spark data generation, LoRA SFT, GRPO with a verifiable reward, vLLM serving, Kafka streaming), but pick a task that is practical, niche, fun to build, and credible to engineers.

The hard constraint is GRPO: it needs a reward our own code can compute, with no human rating. Whatever the task is, we must be able to check the model's output automatically.

## Options considered
- **Puzzle solver (original)** — cleanest possible verifier and zero data problems. But: nobody would use it, and it's a toy to explain to an engineer.
- **Text-to-SQL** — real, verifiable (run the query, compare rows). But: extremely common, and commercial products already do it.
- **Broken-config fixer** — verifiable by schema validation, good Databricks adjacency. But: tied to one platform's file formats, which was explicitly not the goal.
- **Spark SQL optimizer / PII redactor / pipeline test generator / data-quality rule writer** — all verifiable and niche. But: each either needs slow Spark runs inside the reward loop, or felt like Spark/Kafka were bolted on rather than needed.
- **Customer behavior + conversation synthesizer** — a genuinely time-consuming real-world task. But: it depends on proprietary data we don't have access to, and the reward only works on data we generate ourselves.
- **Incident root-cause analyzer** *(chosen)* — a model reads telemetry from a broken system (logs, metrics, alerts) and says what broke, where, and in what order.

## Decision
Build an incident root-cause analyzer, trained on incidents from a microservice system we simulate ourselves. Same base model (Qwen3-1.7B, see 0002) and same pipeline as before.

## Why
- **No outside data needed.** We build a toy system (checkout, payments, inventory, database, cache) and a fault injector (memory leak, bad deploy, slow database, retry storm, expired certificate). Because we cause every fault, we know the true root cause of every incident. That is the planted ground truth the reward needs.
- **A hard-to-fake reward.** Root-cause service and fault type must match the truth; timeline events must be in the correct order; every log line the model cites must actually exist in the input (so it can't invent evidence); output must follow the format; naming extra culprits is penalized.
- **Every technology has a real job.** Spark simulates thousands of incidents and joins logs with metrics into one training table on Delta. Kafka is how real telemetry already flows, so streaming simulated logs into the model is the natural design. vLLM serves it. The base vs. SFT vs. GRPO vs. FP8 comparison table is unchanged.
- **Engineers recognize the problem** immediately, which makes it easy to demo.

## Trade-offs accepted
- Simulated incidents are cleaner than real ones. Mitigation: add noise (unrelated errors, missing log lines) to the generator and hand-write a few messy held-out test cases.
- The reward checks diagnosis, not how well the explanation reads. Mitigation: review sampled outputs by hand before trusting the reward curve.
- Commercial products exist in this space. Our angle is a small, self-hosted model specialized to one system, not a general tool.
- Logs make inputs long (several thousand tokens), which raises training cost per example compared to the puzzle task. See 0009.

## Effect on earlier entries
Entries 0002, 0003, 0004 and 0006 were written with the puzzle task in mind and still say so. Their reasoning (small model, LoRA for a narrow task, GRPO because we have a computable reward, Spark for data generation) still holds for the new task, so they are annotated rather than rewritten.
