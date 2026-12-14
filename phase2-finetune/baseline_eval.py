"""
Baseline: how good is the UNTRAINED Qwen3-1.7B at transaction enrichment?

Two steps, kept separate so scoring can be redone without re-running the GPU:
  1. generate: run the model on a sample of each held-out test set, save every
     raw reply to outputs/<name>.jsonl            (needs GPU, ~minutes)
  2. score:    grade each reply with reward.py and print a results table
                                                   (CPU, instant, any lam)

    python3 baseline_eval.py --name base                       # both steps
    python3 baseline_eval.py --name base --score-only          # step 2 only

The same script will re-score the SFT and GRPO models later (--model path).
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict

from prompt import build_prompt
from reward import grade, score, summarize, sweep
from txn_generator import generate_all

SPLITS = ("test_seen", "test_unseen")
LAMS = (0, 0.5, 1, 2, 5, 10)
ALWAYS_UNKNOWN = '{"merchant": "unknown", "category": "unknown"}'


def sample_rows(seed, scale, n_per_split):
    """Same rows every run (fixed seeds), so base/SFT/GRPO see identical inputs."""
    rows = generate_all(seed, scale)
    rng = random.Random(0)
    picked = []
    for split in SPLITS:
        pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["raw"])
        picked += rng.sample(pool, min(n_per_split, len(pool)))
    return picked


def generate(model_path, rows, batch_size, max_new_tokens, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"  # decoder-only models must be padded on the left
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:  # fine-tuned: add the trained LoRA matrices, then fold them into the weights
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()

    out, t0 = [], time.time()
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [build_prompt(tok, r["raw"]) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy: same answer every run
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = gen[:, enc["input_ids"].shape[1]:]
        for r, text in zip(batch, tok.batch_decode(new_tokens, skip_special_tokens=True)):
            out.append({**r, "completion": text})
        print(f"  {len(out)}/{len(rows)} done, {time.time() - t0:.0f}s", flush=True)
    return out


def table(records, label):
    """One block of results per split, plus a per-kind breakdown at lam=1."""
    print(f"\n=== {label} ===")
    cols = ["n", "exact_match", "category_accuracy", "wrong_rate", "abstain_rate", "malformed_rate"]
    print(f"{'split':14}" + "".join(f"{c:>19}" for c in cols))
    for split in SPLITS:
        recs = [r for r in records if r["split"] == split]
        if not recs:
            continue
        s = summarize([grade(r["completion"], r["merchant"], r["category"]) for r in recs])
        print(f"{split:14}" + "".join(
            f"{s[c]:>19}" if c == "n" else f"{s[c]:>19.1%}" for c in cols))

    print("\nmean reward at different error penalties (same outputs, re-scored):")
    print(f"{'split':14}" + "".join(f"{'lam=' + str(l):>10}" for l in LAMS))
    for split in SPLITS:
        recs = [r for r in records if r["split"] == split]
        if not recs:
            continue
        sw = sweep([grade(r["completion"], r["merchant"], r["category"]) for r in recs], LAMS)
        print(f"{split:14}" + "".join(f"{sw[l]:>10.3f}" for l in LAMS))

    print("\nexact match by kind (all splits):")
    by_kind = defaultdict(list)
    for r in records:
        by_kind[r["kind"]].append(grade(r["completion"], r["merchant"], r["category"]))
    for kind, gs in sorted(by_kind.items()):
        s = summarize(gs)
        print(f"  {kind:10} n={s['n']:<4} exact={s['exact_match']:.1%} "
              f"cat={s['category_accuracy']:.1%} wrong={s['wrong_rate']:.1%} "
              f"abstain={s['abstain_rate']:.1%} malformed={s['malformed_rate']:.1%}")


def show_examples(records, k=8):
    """Read some raw replies. Numbers hide failure modes; examples reveal them."""
    rng = random.Random(1)
    bad = [r for r in records if grade(r["completion"], r["merchant"], r["category"])["malformed"]]
    print(f"\n--- {min(k, len(bad))} of {len(bad)} malformed replies ---")
    for r in rng.sample(bad, min(k, len(bad))):
        print(f"{r['raw']!r}\n   truth: {r['merchant']} / {r['category']}\n   reply: {r['completion']!r}")
    ok = [r for r in records if r not in bad]
    print(f"\n--- {min(k, len(ok))} well-formed replies ---")
    for r in rng.sample(ok, min(k, len(ok))):
        g = grade(r["completion"], r["merchant"], r["category"])
        print(f"{r['raw']!r}\n   truth: {r['merchant']} / {r['category']}"
              f"\n   reply: {r['completion']!r}  [merchant={g['merchant']}, category={g['category']}]")


def floor_row(records):
    """Reference: a 'model' that always answers unknown. Any real model must beat this."""
    fake = [{**r, "completion": ALWAYS_UNKNOWN} for r in records]
    table(fake, "REFERENCE: always answers unknown (the floor to beat)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base", help="label for the output file")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--n", type=int, default=400, help="rows per test split")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--adapter", default=None, help="path to a trained LoRA adapter (SFT/GRPO)")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, f"{a.name}.jsonl")

    if not a.score_only:
        rows = sample_rows(a.seed, a.scale, a.n)
        print(f"generating {len(rows)} replies with {a.model} ...", flush=True)
        records = generate(a.model, rows, a.batch_size, a.max_new_tokens, a.adapter)
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"saved {path}")
    with open(path) as f:
        records = [json.loads(line) for line in f]

    table(records, f"{a.name}: {a.model}" + (f" + {a.adapter}" if a.adapter else ""))
    floor_row(records)
    show_examples(records)


if __name__ == "__main__":
    main()
