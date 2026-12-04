"""Sanity checks for txn_generator.py. Run: python3 test_txn_generator.py"""
import re
from collections import defaultdict

import txn_generator as g


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def test_deterministic():
    assert g.generate_all(1, 1.0) == g.generate_all(1, 1.0)
    assert g.generate_all(1, 1.0) != g.generate_all(2, 1.0)


def test_surface_forms_unique_across_merchants():
    owner = {}
    for m in g.ALL_MERCHANTS:
        for f in m.forms:
            assert owner.setdefault(f, m.canonical) == m.canonical, f"{f!r} shared"


def test_categories_valid_and_canonical_unique():
    names = [m.canonical for m in g.ALL_MERCHANTS]
    assert len(names) == len(set(names))
    assert all(m.category in g.CATEGORIES for m in g.ALL_MERCHANTS)


def test_no_conflicting_labels():
    rows = g.generate_all(3, 2.0)
    labels = defaultdict(set)
    for r in rows:
        labels[r["raw"]].add((r["merchant"], r["category"]))
    assert all(len(v) == 1 for v in labels.values())


def test_unseen_merchants_only_in_test_unseen():
    rows = g.generate_all(5, 2.0)
    unseen = {m.canonical for m in g.ALL_MERCHANTS if g.is_unseen_merchant(m, 5)}
    assert unseen, "expected some held-out merchants"
    for r in rows:
        if r["merchant"] in unseen:
            assert r["split"] == "test_unseen"
        else:
            assert r["split"] != "test_unseen"


def test_special_kinds():
    rows = g.generate_all(5, 2.0)
    for r in rows:
        if r["kind"] == "no_signal":
            assert (r["merchant"], r["category"]) == ("unknown", "unknown")
        if r["kind"] == "p2p":
            assert r["category"] == "transfers"
        if r["kind"] in ("chain", "local"):
            assert r["category"] not in ("unknown", "transfers")


def test_merchant_name_survives_truncation():
    """Labels are fair: the start of some surface form is still in the string."""
    forms = {m.canonical: m.forms for m in g.ALL_MERCHANTS}
    for r in g.generate_all(9, 2.0):
        if r["kind"] not in ("chain", "local", "p2p"):
            continue
        raw = norm(r["raw"])
        assert any(norm(f)[:8] in raw for f in forms[r["merchant"]]), r


def test_lengths_sane():
    for r in g.generate_all(9, 2.0):
        assert 3 <= len(r["raw"]) <= 70, r


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
