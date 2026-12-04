# 0010: Capstone project — transaction enrichment (supersedes 0008)

## Context
0008 chose an incident root-cause analyzer. On review it felt like a developer problem, and it said little about customer-facing work, which is what a Forward Deployed Engineer (FDE) does: embed with a customer, scope their problem, ship a solution on messy data. The goal is an FDE, SWE or solutions-engineer role at Databricks, so the project should be tellable as a customer engagement in a real industry.

Constraint unchanged: GRPO needs a reward our own code can compute, so every candidate needs an automatically checkable output and data we can generate ourselves.

## The problem and the job to be done
Raw card transaction strings are built for bank-to-bank clearing, not people: `SQ *BLUE BOTTLE`, `AMZN Mktp NL`, `PAYMENT THANK YOU`. A [developer write-up](https://dev.to/wes_dieleman/parsing-bank-transaction-strings-is-way-harder-than-you-think-4ao1) lists the failures: one merchant in many forms, keyword rules that misfile (`UBER EATS` as transport), wallet and processor prefixes hiding the merchant, and strings with no merchant signal at all.

Job to be done: when a raw string arrives, return the merchant and a category so customers recognize their spending and the product's numbers are trustworthy. When the string has no real signal, say "unknown" instead of guessing, because a confident wrong label is worse than none.

Customer framing: a bank or fintech data team whose rules cover common merchants but not the long tail, and who may not want transaction data sent to an outside API.

## Options considered
- **Incident root-cause analyzer (0008)** — clean reward, no outside data. But: a developer problem with no customer or industry story.
- **Manufacturing diagnosis** (sensor data + technician notes to root cause) — manufacturing is a cited FDE industry and the reward design carries over. But: weaker personal fit, and I did not verify the specific pain points. Runner-up.
- **Medical bill auditor** — strong story. But: needs healthcare domain knowledge, and wrong audits carry real stakes.
- **Community event normalizer** — high personal interest. But: no customer story to tell.
- **Text-to-SQL, config fixer, customer-signal synthesizer** — rejected earlier (too common, platform-specific, or needs data we cannot access).
- **Transaction enrichment** *(chosen)*.

## Decision
Build a transaction enrichment model on the same base model (Qwen3-1.7B, 0002) and the same pipeline (Spark, LoRA SFT, GRPO, vLLM, Kafka).

## Why
- **Reward is code-checkable.** We generate each string from a known merchant, applying realistic messiness (processor prefixes, truncation, store numbers, wallet and processor chains, peer-to-peer payments). The truth is known. Reward: merchant and category match, plus credit for correctly answering "unknown" on no-signal strings and a penalty for a confident wrong answer. That last term is hard to game.
- **Industry story.** Finance and payments are among the FDE industries I found cited, and payments companies are Databricks customers. Evidence is one Databricks posting plus an FDE role analysis, so this is a reasoned bet, not a verified pattern.
- **Technologies have real jobs.** Spark generates and enriches transactions in bulk and saves to Delta. Kafka carries a live transaction stream, which is how card transactions already move. vLLM serves the model.
- **Personal demo.** A small rules layer over the categories can show which candidate credit card would earn the most, using made-up transactions only, never real statements.

## Trade-offs accepted
- Synthetic strings are cleaner than real ones. Mitigation: a noise model, plus a hand-written held-out test set that looks real.
- Categories like coffee vs. dining are a judgment call. We define our own taxonomy, which matches how card reward programs work anyway.
- Enrichment products already exist. The value here is showing we can build and defend the alternative, not novelty.
- The argument that a small self-hosted model beats an API model on cost at bank volumes is my reasoning, not sourced. We measure it in Stage 8 instead of asserting it.
- No single project shows the customer-facing skills. We compensate by writing it up with a scoping brief, success metrics and a cost comparison.

## Effect on earlier entries
0008 is kept and marked superseded. 0002, 0003, 0004, 0006 and 0009 are annotated to point here.
