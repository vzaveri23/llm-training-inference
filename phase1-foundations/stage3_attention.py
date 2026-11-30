"""
Stage 3 apply: hand-build causal self-attention, then multi-head attention,
and confirm both match torch.nn.functional.scaled_dot_product_attention.

Run: python3 stage3_attention.py
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# 1. Single-head causal self-attention, built from scratch
# ---------------------------------------------------------------------------
def causal_self_attention(x, Wq, Wk, Wv):
    """
    x:  (batch, seq_len, d_model)   -- token embeddings
    Wq, Wk, Wv: (d_model, d_model)  -- learned projection matrices
    returns: (batch, seq_len, d_model)
    """
    B, T, d_model = x.shape

    # Project the same input embeddings into three separate "roles".
    # Nothing structural distinguishes Q/K/V -- just three different
    # learned linear layers applied to the same x.
    Q = x @ Wq   # (B, T, d_model)
    K = x @ Wk
    V = x @ Wv

    # Raw attention scores: how much should token i attend to token j?
    scores = Q @ K.transpose(-2, -1)          # (B, T, T)

    # Scale by sqrt(d_k) so the variance of the dot products doesn't grow
    # with d_model -- without this, softmax saturates into near one-hot
    # outputs and gradients vanish.
    scores = scores / (d_model ** 0.5)

    # Causal mask: token i must not see token j > i (the future).
    # Set those positions to -inf so softmax sends them to ~0.
    causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
    scores = scores.masked_fill(causal_mask, float("-inf"))

    # Softmax turns scores into a probability distribution over positions
    # <= i, for every query position i.
    attn_weights = torch.softmax(scores, dim=-1)   # (B, T, T)

    # Weighted sum of the Value vectors using those probabilities.
    out = attn_weights @ V                          # (B, T, d_model)
    return out


# ---------------------------------------------------------------------------
# 2. Multi-head attention: split d_model across n_heads smaller heads,
#    run attention independently per head, concatenate, project back down.
# ---------------------------------------------------------------------------
def multi_head_attention(x, Wq, Wk, Wv, Wo, n_heads):
    B, T, d_model = x.shape
    d_head = d_model // n_heads

    Q = x @ Wq
    K = x @ Wk
    V = x @ Wv

    # (B, T, d_model) -> (B, n_heads, T, d_head)
    def split_heads(t):
        return t.view(B, T, n_heads, d_head).transpose(1, 2)

    Qh, Kh, Vh = split_heads(Q), split_heads(K), split_heads(V)

    scores = Qh @ Kh.transpose(-2, -1) / (d_head ** 0.5)   # (B, n_heads, T, T)
    causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
    scores = scores.masked_fill(causal_mask, float("-inf"))
    attn_weights = torch.softmax(scores, dim=-1)

    out = attn_weights @ Vh                                 # (B, n_heads, T, d_head)
    out = out.transpose(1, 2).contiguous().view(B, T, d_model)  # back to (B, T, d_model)
    return out @ Wo


if __name__ == "__main__":
    B, T, d_model, n_heads = 2, 6, 32, 4

    x = torch.randn(B, T, d_model, device=device)
    Wq = torch.randn(d_model, d_model, device=device) * 0.02
    Wk = torch.randn(d_model, d_model, device=device) * 0.02
    Wv = torch.randn(d_model, d_model, device=device) * 0.02
    Wo = torch.randn(d_model, d_model, device=device) * 0.02

    # --- check 1: single-head implementation vs PyTorch's SDPA ---
    mine_single = causal_self_attention(x, Wq, Wk, Wv)

    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    ref_single = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

    diff_single = (mine_single - ref_single).abs().max().item()
    print(f"[single-head]  max abs diff vs SDPA: {diff_single:.2e}")

    # --- check 2: multi-head implementation vs PyTorch's SDPA (per-head) ---
    mine_multi = multi_head_attention(x, Wq, Wk, Wv, Wo, n_heads)

    d_head = d_model // n_heads
    def split_heads(t):
        return t.view(B, T, n_heads, d_head).transpose(1, 2)
    ref_multi = F.scaled_dot_product_attention(
        split_heads(Q), split_heads(K), split_heads(V), is_causal=True
    )
    ref_multi = ref_multi.transpose(1, 2).contiguous().view(B, T, d_model) @ Wo

    diff_multi = (mine_multi - ref_multi).abs().max().item()
    print(f"[multi-head]   max abs diff vs SDPA: {diff_multi:.2e}")

    print("\nBoth should be ~1e-6 or smaller (float32 rounding only).")
    print(f"Running on: {device}")
