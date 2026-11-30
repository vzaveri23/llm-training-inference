# Concept Q&A Log

Short TLDRs of clarifying questions asked while working through the roadmap,
so answers are easy to find again later instead of buried in chat history.
Organized by stage.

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

**Q: Why does GPU memory change between stages of a training step, by how much, and why?**
Measured on an 805M-param model in fp16 (1 "model-sized copy" = 1.5 GB):

| Stage | Memory | Change | Cause |
|---|---|---|---|
| Weight load | 1.50 GB | n/a | the weights themselves (2 bytes/param) |
| After forward | 1.54 GB | +0.04 | activations saved for backward (small: batch of 64) |
| After backward | 3.02 GB | +1.48 | gradients, one per weight (+1.5), saved activations freed |
| After optimizer step | 6.02 GB | +3.00 | Adam's two buffers (momentum + variance), 1.5 GB each |
| Peak | 7.52 GB | n/a | optimizer's temporary scratch copy (~1.5 GB) while updating; freed after |

So steady state = weights + grads + 2 Adam buffers = 4 model-sized copies.
The "16 bytes/param" rule is higher (12 GB here) because it assumes true
mixed-precision training: fp32 master weights and fp32 Adam buffers for
numerical stability. My script ran everything in fp16 (8 bytes/param), which
is cheaper but riskier over long runs. Activations are tiny in this toy
setup; in real LLM training they grow with batch size x sequence length x layers.
