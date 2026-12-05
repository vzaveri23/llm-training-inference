"""Checks for reward.py. Run: python3 test_reward.py"""
import reward as r


def J(m, c):
    return f'{{"merchant": "{m}", "category": "{c}"}}'


def test_worked_examples_from_design_discussion():
    # real string
    assert r.reward(J("Five Guys", "dining"), "Five Guys", "dining") == 1.0
    assert r.reward(J("unknown", "unknown"), "Five Guys", "dining") == 0.0
    assert r.reward(J("Five Guys", "shopping"), "Five Guys", "dining") == 0.0
    # no-signal string
    assert r.reward(J("unknown", "unknown"), "unknown", "unknown") == 1.0
    assert r.reward(J("Walmart", "shopping"), "unknown", "unknown") == -1.0
    # malformed
    assert r.reward("I think it is Five Guys", "Five Guys", "dining") == -1.0


def test_normalization():
    assert r.reward(J("McDonalds", "dining"), "McDonald's", "dining") == 1.0
    assert r.reward(J("  five  GUYS ", "dining"), "Five Guys", "dining") == 1.0
    assert r.reward(J("Blue Bottle", "coffee"), "Blue Bottle Coffee", "coffee") == 0.0  # merchant wrong


def test_parsing_rules():
    assert r.parse_answer("<think>hmm</think>" + J("Aldi", "groceries")) == ("Aldi", "groceries")
    assert r.parse_answer("```json\n" + J("Aldi", "groceries") + "\n```") == ("Aldi", "groceries")
    assert r.parse_answer(J("Aldi", "food")) is None            # category not in list
    assert r.parse_answer('{"merchant": "Aldi"}') is None       # missing key
    assert r.parse_answer('{"merchant":"Aldi","category":"groceries","x":1}') is None
    assert r.parse_answer('{"merchant": 5, "category": "groceries"}') is None
    assert r.parse_answer("") is None and r.parse_answer(None) is None
    assert r.parse_answer(J("Aldi", "Groceries")) == ("Aldi", "groceries")  # category case ignored


def test_lambda_scales_only_the_penalty():
    g = r.grade(J("Walmart", "shopping"), "unknown", "unknown")
    assert [r.score(g, lam) for lam in (0, 1, 2)] == [0.0, -1.0, -2.0]
    ok = r.grade(J("Aldi", "groceries"), "Aldi", "groceries")
    assert all(r.score(ok, lam) == 1.0 for lam in (0, 1, 5))


def test_malformed_never_beats_worst_valid_answer():
    worst_valid = lambda lam: r.score(r.grade(J("X", "shopping"), "unknown", "unknown"), lam)
    for lam in (0, 0.5, 1, 2, 5, 10):
        assert r.score({"malformed": True, "merchant": None, "category": None}, lam) <= worst_valid(lam)


def test_break_even_confidence():
    """Guessing a field beats 'unknown' only if P(correct) > lam/(1+lam)."""
    for lam in (0.5, 1, 2, 5):
        p_star = lam / (1 + lam)
        ev = lambda p: p * r.CREDIT - (1 - p) * r.CREDIT * lam
        assert abs(ev(p_star)) < 1e-12
        assert ev(p_star + 0.05) > 0 > ev(p_star - 0.05)


def test_always_unknown_is_not_a_winning_strategy():
    rows = [("Five Guys", "dining")] * 19 + [("unknown", "unknown")]
    grades = [r.grade(J("unknown", "unknown"), m, c) for m, c in rows]
    perfect = [r.grade(J(m, c), m, c) for m, c in rows]
    assert r.summarize(grades)["mean_reward"] < 0.1 < r.summarize(perfect)["mean_reward"]


def test_sweep_and_summary():
    grades = [
        r.grade(J("Aldi", "groceries"), "Aldi", "groceries"),
        r.grade(J("Aldi", "shopping"), "Aldi", "groceries"),
        r.grade(J("unknown", "unknown"), "Aldi", "groceries"),
        r.grade("garbage", "Aldi", "groceries"),
    ]
    s = r.summarize(grades)
    assert (s["n"], s["exact_match"], s["malformed_rate"], s["abstain_rate"]) == (4, 0.25, 0.25, 0.25)
    sw = r.sweep(grades)
    assert sw[0] > sw[1] > sw[10]   # a harsher penalty can only lower the score here


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
