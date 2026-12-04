# 0004: RL method — GRPO

> Update (see [0010](0010-capstone-transaction-enrichment.md)): the verifier is now the transaction-enrichment reward (merchant and category match, with credit for a correct "unknown"), not a puzzle checker. The reasoning below still holds.

## Context
After SFT, we want to push the model to actually get more puzzles right, optimizing directly against a reward we can compute automatically (a verifier function) rather than against a fixed set of example solutions — and without a budget for human-labeled preference data.

## Options considered
- **SFT only, no RL** — simplest option. But: SFT only imitates the training solutions; it never directly optimizes for "did you get the right answer," so performance plateaus below what's achievable once imitation stops helping.
- **PPO** — the standard RLHF algorithm, well understood and battle-tested. But: requires a separate learned value/critic network, which roughly doubles the model memory in play and adds real training instability and hyperparameter-tuning burden — heavy for a single-GPU side project.
- **DPO** — simpler than PPO, no explicit reward model or critic needed. But: it's built around *pairwise preference data* (a chosen completion vs. a rejected one), which is an awkward fit here since we already have a clean scalar reward from the verifier, not preference pairs to construct.
- **GRPO** *(chosen)* — samples a group of completions per prompt, scores each directly with the reward function, and uses the group's own average score as the baseline instead of a learned critic.

## Decision
GRPO (Group Relative Policy Optimization).

## Why
GRPO is the best structural match for "we have a programmatic reward function, not preference pairs," and it needs meaningfully less GPU memory than PPO since there's no separate critic model to train and hold in memory. It's also the same algorithm behind DeepSeek-R1 and DeepSeekMath's reasoning gains on a similar class of problem (verifiable, structured tasks with a clear right answer) — directly relevant prior art for a puzzle-solving capstone, and a concrete, well-known reference point to discuss in an interview.

## Trade-offs accepted
Reward hacking is a real risk with any reward-driven RL approach — the model can find a shortcut that scores well on the reward function without actually solving the task better. This is exactly why the workflow includes a short dry run (10-20 steps) with manual reading of completions *before* committing to a full training run, rather than trusting the reward curve blindly.
