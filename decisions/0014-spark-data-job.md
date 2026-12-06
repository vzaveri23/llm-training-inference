# 0014: Spark data job (how training data is generated, cleaned and saved)

Status: accepted (2026-12-05). Builds on 0006 (why Spark/Databricks).

## What the job does
`phase2-finetune/spark_generate_data.py` (a Databricks notebook):
1. Builds a work list of (merchant, shard) pairs: 303 merchants x 6 shards.
2. A Python UDF calls `generate_for_merchant` for each pair on the workers; rows are exploded into a table.
3. Drops strings that two merchants could both produce (conflicting labels), dedupes the rest, keeps only `train`/`val`.
4. Asserts zero leakage into the baseline test sets, then writes Delta tables `txn_train`, `txn_val` and two `.jsonl` exports.

## Choices and trade-offs
| Choice | Picked | Alternative | Why / cost |
|---|---|---|---|
| Fixed `split_seed=7`, varying generation `seed` per shard | yes | one big seed | More data without moving the test sets. With a different split seed the held-out merchants would change, and training would leak into the "unseen" test. Tested in `test_more_training_data_never_leaks_into_test_sets`. |
| Generator loaded by running its source in the notebook | `exec` | `import` from a workspace/Git folder | Several reports show serverless workers raising `ModuleNotFoundError` for modules imported from workspace folders, and Databricks docs say the working directory is not guaranteed. Running the source in the notebook means Spark ships the functions to workers by value. Cost: slightly unusual code; the file is still unit-tested normally. |
| Python UDF + explode | yes | pandas UDF / `mapInPandas` | Simplest to read and explain. Slower per row, irrelevant at 60k rows. |
| ~61k unique rows (6 shards) | yes | 1 shard (12k) or 12 (117k) | Each shard adds ~9.5k unique rows; strings repeat across shards (short ones like `TRADER JOES`), so dedupe matters. 61k keeps one SFT epoch to under an hour on the L4 (estimate, to be measured). |
| Output as `.jsonl` through the Volume | yes | Delta read from the pod | The pod cannot read Databricks tables; Free Edition restricts outbound traffic. Delta tables stay the source of truth. |

## Honest limits
- Data is synthetic and cleaner than real bank strings; a small hand-written realistic test set is still planned.
- Verified on local Spark (4 workers): 61,399 rows, no leakage. Not yet run on Databricks serverless, whose UDF behavior differs; first run may need a fix.
- Spark is not strictly needed at 60k rows; it is here to learn the tool and so the job scales if the data grows 100x.
