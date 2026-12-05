"""
Reward / grader for transaction enrichment (decision 0012).

The model answers with a small JSON object:
    {"merchant": "Five Guys", "category": "dining"}
Either field may be "unknown". Each field is graded against the truth we
generated:
    correct (incl. a correct "unknown")   -> +0.5
    "unknown" when a real answer existed  ->  0
    wrong answer                          -> -0.5 * lam
A reply that cannot be parsed, or whose category is not in the list, is
"malformed" and scores -max(1, lam), which is never better than the worst
valid outcome (both fields wrong = -lam).

lam is the penalty for a wrong answer relative to the credit for a right one.
A guess beats answering "unknown" only when P(correct) > lam / (1 + lam).

Grading is separated from scoring: grade() records what happened per field,
and score() turns that into a number for any lam. So one set of model outputs
can be re-scored at many lam values (see sweep()) with no new inference.
"""
import json
import re
from collections import Counter

from txn_generator import CATEGORIES, UNKNOWN

CREDIT = 0.5


def normalize(s):
    """Case, spacing and punctuation are ignored: McDonalds == McDonald's."""
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def parse_answer(text):
    """Return (merchant, category) or None if the reply is malformed.

    Accepts a reply that has reasoning before it (<think>...</think>) or a
    code fence around the JSON. Requires exactly the two expected keys, both
    strings, and a category from the fixed list."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"merchant", "category"}:
        return None
    merchant, category = obj["merchant"], obj["category"]
    if not isinstance(merchant, str) or not isinstance(category, str):
        return None
    category = category.strip().lower()
    if category not in CATEGORIES or not merchant.strip():
        return None
    return merchant.strip(), category


def _grade_field(pred, truth):
    if normalize(pred) == normalize(truth):
        return "correct"
    if normalize(pred) == normalize(UNKNOWN):
        return "abstain"
    return "wrong"


def grade(text, truth_merchant, truth_category):
    """What happened, independent of lam."""
    parsed = parse_answer(text)
    if parsed is None:
        return {"malformed": True, "merchant": None, "category": None}
    merchant, category = parsed
    return {
        "malformed": False,
        "merchant": _grade_field(merchant, truth_merchant),
        "category": _grade_field(category, truth_category),
    }


def score(g, lam=1.0):
    """Turn a grade into a reward for a given wrong-answer penalty lam >= 0."""
    if g["malformed"]:
        return -max(1.0, lam)
    total = 0.0
    for field in ("merchant", "category"):
        if g[field] == "correct":
            total += CREDIT
        elif g[field] == "wrong":
            total -= CREDIT * lam
    return total


def reward(text, truth_merchant, truth_category, lam=1.0):
    return score(grade(text, truth_merchant, truth_category), lam)


def summarize(grades, lam=1.0):
    """Headline numbers for a list of grades."""
    n = len(grades)
    fields = [(g["merchant"], g["category"]) for g in grades if not g["malformed"]]
    answered_wrong = sum(1 for m, c in fields if "wrong" in (m, c))
    abstained = sum(1 for m, c in fields if "abstain" in (m, c))
    exact = sum(1 for m, c in fields if m == "correct" and c == "correct")
    return {
        "n": n,
        "mean_reward": sum(score(g, lam) for g in grades) / n,
        "exact_match": exact / n,
        "malformed_rate": sum(g["malformed"] for g in grades) / n,
        "abstain_rate": abstained / n,
        "wrong_rate": answered_wrong / n,
        "category_accuracy": Counter(g["category"] for g in grades)["correct"] / n,
    }


def sweep(grades, lams=(0, 0.5, 1, 2, 5, 10)):
    """Re-score the same outputs at several penalties (no new inference)."""
    return {lam: summarize(grades, lam)["mean_reward"] for lam in lams}
