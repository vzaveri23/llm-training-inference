"""
The one prompt used everywhere: baseline scoring, SFT training, GRPO, serving.
Keeping it in one file matters: a model fine-tuned on one prompt and tested on
another is a common silent bug.
"""
from txn_generator import CATEGORIES

SYSTEM = (
    "You clean up raw credit card transaction descriptions.\n"
    "Given one raw description, reply with ONLY a JSON object with exactly two keys:\n"
    '  "merchant": the real merchant name, properly written (for example "Five Guys")\n'
    '  "category": one of: ' + ", ".join(CATEGORIES) + "\n"
    'If the description does not contain enough information to tell, use "unknown" '
    "for that field. A wrong answer is worse than \"unknown\".\n"
    "Reply with the JSON object and nothing else."
)


def build_messages(raw):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": raw},
    ]


def build_prompt(tokenizer, raw):
    """Chat-template the prompt. Qwen3's thinking mode is switched off so the
    model answers directly (short, cheap, easy to grade)."""
    return tokenizer.apply_chat_template(
        build_messages(raw),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
