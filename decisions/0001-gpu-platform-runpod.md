# 0001: GPU rental platform — Runpod

## Context
Needed on-demand GPU access for inference/training on a ~1.7B-parameter model, for short, irregular sessions, on a tight budget, with no prior cloud-infra experience.

## Options considered
- **Google Colab / Kaggle** — free or near-free, zero setup. But: session time limits, can disconnect mid-run, no reliable persistent storage model, and not representative of how a GPU is actually rented/managed in production work.
- **Lambda Labs** — on-demand GPU cloud, competitive pricing, simple UI. But: has historically had capacity/availability issues for popular GPU types, and less granular stop/start billing control.
- **AWS / GCP / Azure GPU VMs** — most powerful and flexible, and arguably the closest to "enterprise" cloud experience (relevant since Databricks itself runs on these clouds). But: real setup overhead (VPCs, IAM, quotas, security groups) that has nothing to do with learning model internals, and typically pricier for small, single-GPU, on-demand usage.
- **Runpod** *(chosen)* — per-second/millisecond billing, one-click Pod deploy from prebuilt PyTorch templates, persistent network volumes, simple stop/start/terminate lifecycle.

## Decision
Runpod.

## Why
Minimizes setup friction so time goes toward learning model internals rather than cloud plumbing, while still being a genuine rented GPU with root/SSH/Jupyter access — not a notebook sandbox — so the muscle memory (deploy, SSH or exec in, `nvidia-smi`, manage storage, tear down) transfers to any other GPU cloud. Per-second billing plus a cheap persistent-volume tier keeps idle cost near zero, which matters for a self-funded side project.

## Trade-offs accepted
Less exposure to enterprise cloud plumbing (IAM, VPCs, quotas) than AWS/GCP would give directly — a real gap if asked about production cloud deployment in an interview. Partially offset later in the roadmap: Modal (serverless, Stage 10-ish of the original plan) and Databricks (built on a major cloud, used for the Spark stage) both add back some of that larger-cloud-platform exposure.
