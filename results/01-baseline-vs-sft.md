# Results 01: untrained Qwen3-1.7B vs LoRA SFT (step 600)

Same 800 held-out rows for both (400 `test_seen`: known merchants, new strings; 400 `test_unseen`: merchants never seen in training). Greedy decoding. Reward at lambda = 1 (wrong answer costs as much as a right one earns; max 1.0).

| | Untrained | SFT step 600 |
|---|---|---|
| test_seen exact match | 34.2% | **100.0%** |
| test_seen category accuracy | 47.0% | 100.0% |
| test_seen mean reward | 0.270 | **1.000** |
| test_unseen exact match | 27.8% | **77.2%** |
| test_unseen category accuracy | 38.8% | 88.2% |
| test_unseen wrong rate | 53.2% | 22.8% |
| test_unseen abstain ("unknown") rate | 28.5% | **0.0%** |
| test_unseen mean reward | 0.128 | **0.695** |
| malformed replies | 1.2% / 4.0% | 0% / 0% |

Mean reward on `test_unseen` as the wrong-answer penalty grows (same outputs re-scored):

| lambda | 0 | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|---|
| SFT step 600 | 0.848 | 0.771 | 0.695 | 0.542 | 0.085 | -0.677 |
| always "unknown" (floor) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Above lambda of about 5, answering "unknown" on every unseen string would beat this model. That is the gap GRPO targets.

## What the remaining `test_unseen` errors look like
- 99% of unseen **local** businesses are exact (their names carry cues like "Espresso", "Grocery").
- Unseen **chains** are the weak spot: 203 of 293 exact (69%).
- Naming conventions the model cannot know for a merchant it has never seen: `99 RANCH MARKET` -> "Ranch Market" (truth "99 Ranch Market"), `BLUEBOTTLE` -> "Blue Bottle" (truth "Blue Bottle Coffee"). Some of these "wrong" answers are arguably right; the grader requires an exact normalized match.
- Category conventions from my taxonomy (decision 0011): Rite Aid -> groceries (truth health), Dunkin' -> dining (truth coffee). Genuinely ambiguous merchants.
- It never says "unknown" on unseen strings, so it never hedges when it is unsure.

## Caveats
- `test_seen` = 100% says the synthetic task is easy for known merchants (it is a lookup over a fixed alias list). Real bank strings are messier; a hand-written realistic test set is still needed before trusting any of this.
- Stopped at step 600 of 1,706 (loss was flat near zero from step ~300). Not compared against a full epoch. Validation loss (0.0016 -> 0.0004 -> 0.0002 at steps 200/400/600) cannot detect memorization because validation shares merchants with training.
- LoRA rank/learning rate are untuned defaults (decision 0015).

## Operational lessons
- Hugging Face kernel lookups through the network volume stalled startup (~5 min) and every `model.eval()`/`model.train()` switch (~5 min each validation). Fix: run with `HF_HUB_OFFLINE=1` once files are cached; scoring then took under a minute.
- The HF cache (symlinks) came back empty after the pod migration; the model is now stored as plain files in `/workspace/models/Qwen3-1.7B`.
- My first full-run ETA ignored the validation stalls and was ~40 minutes too optimistic. Measure with validation enabled.
