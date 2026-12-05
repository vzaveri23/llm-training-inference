import json, os, tempfile, subprocess, sys
from baseline_eval import sample_rows, SPLITS
from prompt import build_messages, SYSTEM
from txn_generator import CATEGORIES


def test_sample_is_deterministic_and_balanced():
    a = sample_rows(7, 3.0, 50)
    b = sample_rows(7, 3.0, 50)
    assert a == b
    assert {s: sum(r["split"] == s for r in a) for s in SPLITS} == {s: 50 for s in SPLITS}


def test_prompt_lists_every_category_and_wraps_input():
    for c in CATEGORIES:
        assert c in SYSTEM
    m = build_messages("SQ *BLUE BOTTLE 123")
    assert m[0]["role"] == "system" and m[1] == {"role": "user", "content": "SQ *BLUE BOTTLE 123"}


def test_score_only_runs_end_to_end_with_fake_outputs():
    rows = sample_rows(7, 3.0, 20)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "fake.jsonl"), "w") as f:
            for i, r in enumerate(rows):
                # perfect, perfect-but-fenced, junk, always-unknown: exercise every branch
                good = json.dumps({"merchant": r["merchant"], "category": r["category"]})
                comp = [good, "```json\n" + good + "\n```", "I think this is a store", '{"merchant":"unknown","category":"unknown"}'][i % 4]
                f.write(json.dumps({**r, "completion": comp}) + "\n")
        out = subprocess.run([sys.executable, "baseline_eval.py", "--name", "fake", "--outdir", d, "--score-only"],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "test_unseen" in out.stdout and "always answers unknown" in out.stdout
