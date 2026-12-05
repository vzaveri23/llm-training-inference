# 0012: Reward function — three-way score with a tunable error penalty

## Context
GRPO (decision 0004) trains against a reward our code computes. The same function also scores the untrained model, the SFT model and the final model, so it defines what "good" means for the whole project. Because some strings have no real signal, the model must be allowed, and rewarded, for saying "unknown".

## Options considered
- **Plain accuracy (+1 right, 0 wrong)** — simplest. But: with no cost for being wrong, guessing always beats saying "unknown", which produces exactly the confident wrong labels we want to avoid.
- **Three-way reward: right > unknown > wrong, with a tunable penalty** *(chosen)* — the recipe used in recent work on abstention (TruthRL, arXiv 2509.25760; Reinforced Hesitation, arXiv 2511.11500; arXiv 2601.20126).
- **Partial credit (fuzzy merchant match, category cost table)** — smoother feedback. But: adds many numbers I would be inventing. Deferred until training curves show a need.
- **Confidence-threshold behavior (the model answers only above a user-set confidence, arXiv 2512.19920)** — one model whose caution is set at deploy time. A strong idea, but a larger build. Kept as a stretch.
- **Judge model (an LLM scores the answer)** — handles open-ended output. But: our answers are checkable by string comparison, so a judge adds cost and a way to be gamed for nothing.

## Decision
Grade each of the two fields (merchant, category) separately: correct +0.5, "unknown" when a real answer existed 0, wrong −0.5·λ. A correct "unknown" on a no-signal string counts as correct. Default λ = 1. A malformed reply scores −max(1, λ).

## Why
- **λ is the one meaningful knob.** A guess beats "unknown" only when P(correct) > λ/(1+λ): 50% at λ=1, about 67% at λ=2, about 83% at λ=5. It is a customer policy choice (a bank that fears mislabeling wants a higher λ).
- **The scale (+0.5) is arbitrary.** GRPO standardizes rewards within each group, so only the ratio of credit to penalty matters.
- **Malformed is tied to the worst valid score** so it can never be an escape route. A fixed −1 would become the better option once λ > 1, and the model could learn to break the format.
- **Grading is separate from scoring.** One set of model outputs can be re-scored at any λ with no new inference, so we can report a precision-vs-coverage curve instead of defending one number.
- **Per-field scoring** gives partial credit for getting the category right with the wrong merchant, which also avoids groups where every sampled answer scores identically.

## Trade-offs accepted
- λ = 1 is a neutral starting point, not a derived optimum. The cited work is on question answering and logic tasks, and its best values may not transfer to transaction strings.
- Merchant matching is strict after normalization (case, spacing, punctuation). `Blue Bottle` vs. `Blue Bottle Coffee` counts as wrong. SFT teaches the naming convention, and accepted aliases can be added if this proves too harsh.
- Higher λ pushes a model toward abstaining more, and we have not yet checked where that stops being useful for this task.
