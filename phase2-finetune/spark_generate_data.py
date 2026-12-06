# Databricks notebook source
# MAGIC %md
# MAGIC # Transaction enrichment: training data (Spark job)
# MAGIC
# MAGIC Generates ~60k labeled card transactions in parallel, cleans them, checks that nothing
# MAGIC leaks into the held-out test sets, and saves them as Delta tables plus two `.jsonl`
# MAGIC files for the GPU pod.
# MAGIC
# MAGIC **Pipeline:** (merchant x shard) work list -> `generate_for_merchant` on Spark workers -> explode
# MAGIC -> drop conflicting + duplicate strings -> keep train/val -> leakage checks -> Delta -> jsonl
# MAGIC
# MAGIC Run the cells top to bottom. Decisions: `decisions/0006` (why Spark) and `0014` (this job).

# COMMAND ----------
# MAGIC %md
# MAGIC ## 1. Config

# COMMAND ----------
CATALOG, SCHEMA, VOLUME = "workspace", "default", "capstone"
VOLUME_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
GENERATOR_PATH = f"{VOLUME_DIR}/txn_generator.py"   # you upload this file in step 1 of the walkthrough

SPLIT_SEED = 7        # MUST stay 7: fixes the held-out merchants and the string->split rule
                      # (the baseline test sets were built with seed 7, scale 3.0)
EVAL_SCALE = 3.0      # the scale the baseline test sets used
GEN_SEED_BASE = 1000  # each shard generates new strings with seed 1000, 1001, ...
NUM_SHARDS = 6        # ~9.5k unique rows per shard after dedupe -> ~60k total
SCALE = 3.0

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Load the generator into this notebook
# MAGIC
# MAGIC We read the file's source and run it *inside the notebook*, instead of `import`ing it. Spark
# MAGIC workers need the code to run the generator, and on serverless compute they cannot reliably
# MAGIC import a module from a workspace folder. Functions defined in the notebook are shipped to
# MAGIC the workers automatically (by value). The last two lines of the file (`if __name__ ==
# MAGIC "__main__"`) are cut off so the command-line part does not run.

# COMMAND ----------
src = open(GENERATOR_PATH).read()
src = src.split('\nif __name__ == "__main__":')[0]
exec(compile(src, "txn_generator.py", "exec"), globals())

print(len(ALL_MERCHANTS), "merchants loaded")
print(generate_for_merchant(ALL_MERCHANTS[0], seed=GEN_SEED_BASE, scale=SCALE, split_seed=SPLIT_SEED)[:3])

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Generate in parallel
# MAGIC
# MAGIC The work list is every (merchant, shard) pair: 303 merchants x 6 shards = 1,818 small jobs.
# MAGIC Each shard uses a different `seed` (different strings) but the same `split_seed` (same held-out
# MAGIC merchants, same split rule), so more data never leaks into the test sets.
# MAGIC
# MAGIC Spark is **lazy**: this cell only builds the plan. Nothing runs until an action (count, write).

# COMMAND ----------
from pyspark.sql import functions as F, types as T

row_type = T.StructType([
    T.StructField("raw", T.StringType()),
    T.StructField("merchant", T.StringType()),
    T.StructField("category", T.StringType()),
    T.StructField("kind", T.StringType()),
    T.StructField("split", T.StringType()),
])

@F.udf(returnType=T.ArrayType(row_type))
def gen_rows(merchant_idx, shard):
    m = ALL_MERCHANTS[merchant_idx]
    rows = generate_for_merchant(m, seed=GEN_SEED_BASE + shard, scale=SCALE, split_seed=SPLIT_SEED)
    return [(r["raw"], r["merchant"], r["category"], r["kind"], r["split"]) for r in rows]

n_merchants = len(ALL_MERCHANTS)
work = spark.range(n_merchants * NUM_SHARDS).select(
    (F.col("id") % n_merchants).cast("int").alias("merchant_idx"),
    F.floor(F.col("id") / n_merchants).cast("int").alias("shard"),
)
raw_rows = work.select(F.explode(gen_rows("merchant_idx", "shard")).alias("r")).select("r.*")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. Clean
# MAGIC
# MAGIC * a string that two different merchants could produce (two different labels) is **dropped**: it is
# MAGIC   ambiguous, so training on it would teach noise
# MAGIC * identical strings with identical labels are **deduplicated**
# MAGIC * only `train` and `val` rows are kept; the `test_*` rows are never used for training

# COMMAND ----------
conflicts = (raw_rows.groupBy("raw")
             .agg(F.countDistinct("merchant", "category").alias("n_labels"))
             .filter("n_labels > 1").select("raw"))

clean = (raw_rows.dropDuplicates(["raw"])
         .join(conflicts, "raw", "left_anti")
         .filter(F.col("split").isin("train", "val"))
         .cache())

print("rows after cleaning:", clean.count())     # first action: this is when Spark actually runs
clean.groupBy("split").count().show()
clean.groupBy("category").count().orderBy(F.desc("count")).show()
clean.groupBy("kind").count().show()

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Leakage checks (these must pass before anything is saved)

# COMMAND ----------
# 5a. held-out merchants never appear in training data
unseen = [m.canonical for m in ALL_MERCHANTS if is_unseen_merchant(m, SPLIT_SEED)]
leaked_merchants = clean.filter(F.col("merchant").isin(unseen)).count()

# 5b. no string from the baseline test sets appears in training data
eval_rows = generate_all(SPLIT_SEED, EVAL_SCALE)
eval_raws = spark.createDataFrame([(r["raw"],) for r in eval_rows if r["split"].startswith("test")], ["raw"])
leaked_strings = clean.join(eval_raws, "raw", "inner").count()

print(f"held-out merchants: {len(unseen)}   leaked into training: {leaked_merchants}")
print(f"test strings: {eval_raws.count()}   leaked into training: {leaked_strings}")
assert leaked_merchants == 0 and leaked_strings == 0, "LEAKAGE - do not train on this data"
print("OK: no leakage")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 6. Save as Delta tables
# MAGIC
# MAGIC Delta = Parquet files + a transaction log. Re-running this cell makes a new table *version*
# MAGIC instead of destroying the old one (see time travel below).

# COMMAND ----------
for split in ("train", "val"):
    (clean.filter(F.col("split") == split).drop("split")
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .saveAsTable(f"{CATALOG}.{SCHEMA}.txn_{split}"))

spark.sql(f"SELECT count(*) AS train_rows FROM {CATALOG}.{SCHEMA}.txn_train").show()
spark.sql(f"SELECT count(*) AS val_rows FROM {CATALOG}.{SCHEMA}.txn_val").show()

# COMMAND ----------
# MAGIC %md
# MAGIC ### Delta time travel (the part Spark alone cannot do)
# MAGIC After you re-run section 6 a second time there will be two versions; query the first one:

# COMMAND ----------
spark.sql(f"DESCRIBE HISTORY {CATALOG}.{SCHEMA}.txn_train") \
     .select("version", "timestamp", "operation", "operationMetrics").show(truncate=False)
# after a second run:
# spark.sql(f"SELECT count(*) FROM {CATALOG}.{SCHEMA}.txn_train VERSION AS OF 0").show()

# COMMAND ----------
# MAGIC %md
# MAGIC ## 7. Export for the GPU pod
# MAGIC
# MAGIC The pod cannot read Databricks tables, so we write plain `.jsonl` files (one JSON row per line)
# MAGIC into the Volume. Download them from the Catalog UI, then upload to the pod.

# COMMAND ----------
for split in ("train", "val"):
    pdf = spark.table(f"{CATALOG}.{SCHEMA}.txn_{split}").toPandas().sample(frac=1.0, random_state=0)  # shuffle
    path = f"{VOLUME_DIR}/{split}.jsonl"
    pdf.to_json(path, orient="records", lines=True)
    print(path, len(pdf), "rows")
