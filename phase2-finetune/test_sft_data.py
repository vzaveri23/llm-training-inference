import json

from reward import grade, score
from sft_data import IGNORE, answer_text, build_example, pad_batch
from txn_generator import generate_all


class FakeTok:
    """Character-level stand-in for the real tokenizer (the real one needs a download)."""
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<sys>" + messages[0]["content"] + "<user>" + messages[1]["content"] + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


END = 1


def test_prompt_is_masked_and_answer_is_scored():
    row = {"raw": "SBUX 9565", "merchant": "Starbucks", "category": "coffee"}
    e = build_example(FakeTok(), row, END, max_len=100000)
    n_prompt = sum(1 for x in e["labels"] if x == IGNORE)
    assert len(e["input_ids"]) == len(e["labels"])
    assert e["labels"][:n_prompt] == [IGNORE] * n_prompt           # prompt never scored
    assert e["labels"][n_prompt:] == e["input_ids"][n_prompt:]      # answer scored on its own tokens
    assert e["input_ids"][-1] == END                                # ends with the stop token
    decoded = "".join(chr(i) for i in e["input_ids"][n_prompt:-1])
    assert json.loads(decoded) == {"merchant": "Starbucks", "category": "coffee"}


def test_too_long_example_is_dropped():
    row = {"raw": "X", "merchant": "A", "category": "coffee"}
    assert build_example(FakeTok(), row, END, max_len=10) is None


def test_pad_batch_aligns_everything():
    a = {"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]}
    b = {"input_ids": [5], "labels": [IGNORE]}
    ids, labels, mask = pad_batch([a, b], pad_id=0)
    assert ids == [[5, 6, 7], [5, 0, 0]]
    assert labels == [[IGNORE, 6, 7], [IGNORE, IGNORE, IGNORE]]
    assert mask == [[1, 1, 1], [1, 0, 0]]


def test_every_training_target_scores_perfectly_with_the_grader():
    """If the model reproduced the target exactly, the reward must be the maximum (1.0).
    This ties the training target to the scoring code, including the unknown rows."""
    rows = generate_all(7, 1.0)
    assert any(r["kind"] == "no_signal" for r in rows)
    for r in rows:
        g = grade(answer_text(r["merchant"], r["category"]), r["merchant"], r["category"])
        assert score(g, 1.0) == 1.0, r
