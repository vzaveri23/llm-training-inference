# 0005: Serving engine — vLLM

## Context
Needed to serve the final fine-tuned model with realistic throughput/latency for benchmarking, and as the backend the Kafka streaming pipeline calls.

## Options considered
- **Plain `transformers.generate()` in a loop** — simplest possible option, zero extra dependencies. But: no continuous batching or paged KV cache, so throughput collapses under any real concurrent load — not representative of how models are actually served in production.
- **TensorRT-LLM** — highest raw performance on NVIDIA hardware via compiled kernels. But: has a real build/compile step per model+GPU combination and a materially steeper setup/debugging curve than this project's scope justifies.
- **SGLang** — strong performance, particularly on prefix-heavy workloads via RadixAttention. But: smaller ecosystem/community footprint than vLLM at the time of choosing, and the project needs one primary engine to go deep on rather than splitting effort across two from the start.
- **vLLM** *(chosen)* — the de facto standard: PagedAttention for efficient KV cache use, continuous batching, broad model support, and an OpenAI-compatible server out of the box.

## Decision
vLLM as the primary, hands-on serving engine.

## Why
Best balance of "representative of real production serving" and "fast to stand up for a single project," and it's the engine most likely to be named directly in a job posting or interview — worth knowing well in depth rather than spreading effort thin across three engines at a shallow level.

## Trade-offs accepted
Not getting hands-on depth with TensorRT-LLM's compiled-kernel performance ceiling or SGLang's prefix-caching advantage — acceptable since the roadmap keeps those as named alternatives to discuss conceptually (what they trade off and when you'd reach for them) rather than stages to implement. Goal here is breadth-aware depth, not exhaustive engine coverage.
