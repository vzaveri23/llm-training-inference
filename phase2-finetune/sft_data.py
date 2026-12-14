"""
Turns rows from train.jsonl / val.jsonl into training examples for SFT.
Pure Python (no torch) so it can be unit-tested on any machine.

One row:   {"raw": "CKO*STARBUCKS #73901 DENVER CO", "merchant": "Starbucks", "category": "coffee", ...}
becomes:   input_ids = [ ...prompt tokens... ][ ...answer tokens... <|im_end|> ]
           labels    = [ -100 -100 ... -100 ][ ...answer tokens... <|im_end|> ]

-100 means "do not score this position". So the model is graded only on the
JSON answer (and on the end-of-turn token that tells it to stop), not on the
instructions or the raw string, which it is always given.
"""
import json

from prompt import build_prompt

IGNORE = -100


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def answer_text(merchant, category):
    """The exact text the model must produce. Same JSON shape reward.py parses."""
    return json.dumps({"merchant": merchant, "category": category})


def build_example(tok, row, end_id, max_len=384):
    """Tokenize prompt and answer separately so we know exactly where the answer starts.
    The prompt is built by prompt.build_prompt: the same function the baseline used,
    so training and testing see identical prompts."""
    prompt_ids = tok(build_prompt(tok, row["raw"]), add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer_text(row["merchant"], row["category"]), add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [end_id]          # teaches the model to stop after the JSON
    ids = prompt_ids + answer_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [IGNORE] * len(prompt_ids) + answer_ids}


def pad_batch(examples, pad_id):
    """Pad every example in a batch to the longest one. Returns plain lists:
    input_ids, labels (padding = -100) and attention_mask (1 = real token)."""
    n = max(len(e["input_ids"]) for e in examples)
    ids, labels, mask = [], [], []
    for e in examples:
        pad = n - len(e["input_ids"])
        ids.append(e["input_ids"] + [pad_id] * pad)
        labels.append(e["labels"] + [IGNORE] * pad)
        mask.append([1] * len(e["input_ids"]) + [0] * pad)
    return ids, labels, mask
