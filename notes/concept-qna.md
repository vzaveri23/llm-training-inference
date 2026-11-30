# Concept Q&A Log

Short TLDRs of clarifying questions asked while working through the roadmap,
so answers are easy to find again later instead of buried in chat history.
Organized by stage.

## General / career planning

**Q: What's the one course to take for Spark/Kafka/big-data as a beginner, given the Databricks goal?**
Rather than a separate course, folded Spark and Kafka directly into the
capstone project instead: PySpark on Databricks Community Edition for
dataset generation (Stage 5) and a local Kafka broker for streaming
inference (Stage 9). Reasoning (and the full trade-off writeup) is in
`decisions/0006-data-processing-spark-databricks.md` and
`decisions/0007-streaming-kafka.md` — hands-on project experience with the
actual target-company stack beats a generic course.

## Stage 5 — fine-tuning (SFT)

**Q: What does SFT look like in simple code — pseudocode and real examples?**
SFT is just standard supervised learning on (prompt, target-completion)
pairs: tokenize `prompt + completion`, mask the loss on the prompt tokens
(only the completion tokens contribute to the loss), run next-token
cross-entropy, backprop, step the optimizer. With LoRA, only small
low-rank adapter matrices get gradients — the base model's weights stay
frozen. The actual implementation (Hugging Face `Trainer` /
`SFTTrainer` + `peft` for LoRA) is something I'll build on the Pod when we
get to Stage 5's apply step, per the "I build, you review" workflow.

## Workflow / tooling

**Q: Will you actually SSH into the Runpod node to write the attention code? Where does the code get written and run?**
At the time this was asked, the answer was "no direct way in" — that
turned out to be wrong once the Runpod MCP server (with `exec-pod`) got
connected. Current, accurate answer: code is authored here, pushed to this
GitHub repo, pulled onto the Pod via `curl` (raw GitHub URL), and run
directly inside the Pod's container via `exec-pod` — no SSH key needed,
no manual copy/paste into Jupyter cells. Output (e.g. diffs against
`torch.nn.functional.scaled_dot_product_attention`) is captured and
reported back directly.

## Stage 4 — GPU memory & the roofline model

**Q: How does batching make decoding compute-bound?**
Loading a weight matrix from memory is a fixed cost regardless of how many
sequences use it. Batch size 1: you move the whole model's weights (`W`
bytes) to do one token's worth of math (~2W FLOPs) → arithmetic intensity
≈ 2, deep in memory-bound territory. Batch of 32: still only one weight load
(`W` bytes), but now 32x the FLOPs → arithmetic intensity ≈ 64, pushed toward
compute-bound. More sequences sharing one weight load = more FLOPs per byte
moved.

**Q: What does "requests" mean in that context — individual user prompts?**
Yes. Each request = one independent prompt/conversation from one user. In a
served model, many different users' in-flight conversations are mid-generation
at the same moment; a server (like vLLM) batches their *current* decode step
together into one forward pass so they all share a single weight load.
"Continuous batching" = the server keeps reshuffling which requests are in
the batch as some finish and new ones arrive, rather than waiting to fill a
fixed batch.

**Q: So batching loads weights once per sequence?**
Correction: once *total* for the whole batch, not once per sequence — that's
the entire point. Each sequence rides along on one shared load instead of
paying for its own.
