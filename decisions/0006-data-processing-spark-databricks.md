# 0006: Data processing — PySpark on Databricks Community Edition

> Update (see [0010](0010-capstone-transaction-enrichment.md) and [0009](0009-cost-budget.md)): the dataset is now generated transaction strings, not puzzles, and Databricks Community Edition has been retired. The platform is now Databricks **Free Edition** (serverless-only, quota-limited, restricted outbound internet). The reasoning below still holds.

## Context
Needed to generate/curate the puzzle dataset used for SFT and GRPO, and — separately and explicitly — wanted hands-on experience with the data-engineering side of the stack a target company (Databricks) is built on.

## Options considered
- **Plain Python / pandas** — by far the simplest option for a dataset this size; the puzzle set genuinely doesn't require distributed processing. But: teaches nothing about the actual target stack, and "I wrote a for-loop" isn't a credible Databricks-relevant story.
- **Ray or Dask** — real distributed Python frameworks, arguably more idiomatically Pythonic than Spark for some workloads. But: neither is the platform the target company is built on, so hands-on time here doesn't transfer to the stated goal.
- **PySpark on Databricks Community Edition** *(chosen)* — the dataset doesn't need Spark's scale, but running it here means writing real DataFrame transformations, partitioning, and a Delta Lake write on the actual platform in question.

## Decision
PySpark, run on Databricks Community Edition, even though the data volume doesn't strictly require distributed processing.

## Why
This is a case where the goal is explicitly interview/resume relevance to a specific company, not solving a genuinely large-data problem — so the "simplest tool for the job" instinct (use pandas) is deliberately overridden in favor of the tool that matches the stated goal (hands-on Spark/Delta Lake experience on the real platform).

## Trade-offs accepted
Real overhead and ceremony (Spark session setup, partition-aware thinking, DataFrame API) for a dataset that doesn't need any of it. Accepted explicitly and knowingly — the point is deliberately practicing the tool, not optimizing this specific pipeline's runtime.
