# 0007: Streaming layer — Kafka

## Context
Wanted hands-on exposure to event-driven/streaming architecture as the practical counterpart to Spark's batch-processing work, wrapped around the vLLM serving stage.

## Options considered
- **No streaming layer (direct synchronous calls only)** — simplest, and arguably sufficient to demo the model itself. But: skips an entire category of production serving architecture (queue-based, decoupled producer/consumer) that shows up constantly at scale.
- **Redis Streams / RabbitMQ** — lighter-weight to stand up than Kafka, and legitimate choices for many real systems. But: Kafka is the dominant name in this space and the one most likely to come up directly in conversation or an interview question.
- **Kafka** *(chosen)*, run locally via Docker or Redpanda — the industry-standard mental model (topics, partitions, consumer groups, offsets) transfers to understanding most other event-streaming systems even where Kafka itself isn't used.

## Decision
Kafka, via a local broker (Docker, or Redpanda as a lighter drop-in).

## Why
Same reasoning as the Spark/Databricks choice (0006): optimizing for which concepts and vocabulary are most likely to matter in interviews and on the job, not for which message queue is technically the lightest fit for a toy single-producer/single-consumer pipeline.

## Trade-offs accepted
Running a full Kafka broker for a pipeline this small is genuine overkill relative to the actual throughput need — accepted deliberately, for the same reason as 0006: the point is practicing the real tool, not minimizing infrastructure for this specific toy workload.
