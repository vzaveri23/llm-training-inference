"""
Stage 4 apply: extend a simple inference-memory calculator into a training-
memory calculator, then run a real forward+backward pass and compare the
formula's prediction against actual nvidia-smi / torch memory numbers.

Run: python3 stage4_memory.py
"""

import torch
import torch.nn as nn

GB = 1024 ** 3


def weights_gb(num_params: int, dtype_bytes: int = 2) -> float:
    """Memory to just hold the model's weights for inference.
    dtype_bytes=2 for fp16/bf16, 4 for fp32.
    """
    return num_params * dtype_bytes / GB


def training_gb(num_params: int) -> float:
    """
    Rough training-memory estimate for mixed-precision training with the
    Adam optimizer, per-parameter breakdown:

      fp16 weights          2 bytes
      fp16 gradients         2 bytes
      fp32 master weights   4 bytes   (Adam keeps an fp32 copy to update)
      fp32 Adam momentum (m) 4 bytes
      fp32 Adam variance (v) 4 bytes
      -------------------------------
      total                16 bytes/param

    This does NOT include activation memory (depends on batch size /
    sequence length / architecture) or CUDA context overhead (~a few
    hundred MB, fixed per process) — both are measured separately below,
    not estimated by this formula.
    """
    bytes_per_param = 2 + 2 + 4 + 4 + 4  # = 16
    return num_params * bytes_per_param / GB


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class TinyMLP(nn.Module):
    """A deliberately small stand-in model, just big enough to produce a
    measurable, non-trivial memory footprint on a single GPU."""

    def __init__(self, d_model=4096, d_ff=16384, n_layers=6):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers.append(nn.Linear(d_model, d_ff))
            layers.append(nn.GELU())
            layers.append(nn.Linear(d_ff, d_model))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}\n")

    # --- 1. Formula-only predictions, no GPU needed ---
    model = TinyMLP()
    n_params = count_params(model)
    print(f"Model params: {n_params:,}")
    print(f"weights_gb (fp16, inference only): {weights_gb(n_params):.4f} GB")
    print(f"training_gb (Adam, 16 bytes/param):  {training_gb(n_params):.4f} GB")
    print()

    if device != "cuda":
        print("No GPU available here — skipping the real forward/backward measurement.")
        raise SystemExit(0)

    # --- 2. Real forward + backward pass, measure actual GPU memory ---
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model = model.half().to(device)  # fp16 weights, matches the formula's assumption
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    batch_size, d_model = 64, 4096
    x = torch.randn(batch_size, d_model, device=device, dtype=torch.float16)

    mem_before_fwd = torch.cuda.memory_allocated() / GB

    out = model(x)
    loss = out.float().pow(2).mean()  # dummy loss in fp32 for stability
    mem_after_fwd = torch.cuda.memory_allocated() / GB

    loss.backward()
    mem_after_bwd = torch.cuda.memory_allocated() / GB

    optimizer.step()  # allocates Adam's m/v state on first step
    mem_after_opt_step = torch.cuda.memory_allocated() / GB

    peak_mem = torch.cuda.max_memory_allocated() / GB

    print("--- Real measurements on GPU ---")
    print(f"torch.cuda.memory_allocated() after weight load:   {mem_before_fwd:.4f} GB")
    print(f"torch.cuda.memory_allocated() after forward pass:  {mem_after_fwd:.4f} GB")
    print(f"torch.cuda.memory_allocated() after backward pass: {mem_after_bwd:.4f} GB")
    print(f"torch.cuda.memory_allocated() after optimizer step:{mem_after_opt_step:.4f} GB")
    print(f"torch.cuda.max_memory_allocated() (peak):          {peak_mem:.4f} GB")
    print()

    print("--- Comparison vs. the 16-bytes/param formula ---")
    print(f"Formula's training_gb() prediction: {training_gb(n_params):.4f} GB")
    print(f"Actual peak allocated (torch):       {peak_mem:.4f} GB")
    print(
        "Gap is mostly activation memory (saved for backward, scales with "
        "batch_size * sequence_length, not accounted for by the per-param "
        "formula) plus allocator overhead/fragmentation. A few hundred MB "
        "of CUDA context overhead sits outside torch's allocator entirely "
        "and only shows up in nvidia-smi, not in memory_allocated()."
    )

    import subprocess
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        print(f"\nnvidia-smi reports (whole GPU, includes CUDA context): {smi.stdout.strip()}")
    except Exception as e:
        print(f"\n(could not run nvidia-smi: {e})")
