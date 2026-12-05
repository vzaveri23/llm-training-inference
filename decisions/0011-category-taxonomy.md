# 0011: Category taxonomy for transaction enrichment

## Context
The model has to output a category for each transaction, and the reward function (step 3) scores that category by exact match. So the category list is a design decision, not a detail: it decides what counts as right.

## Options considered
- **Coarse list (about 6 categories, e.g. food, transport, shopping, bills, health, other)** — easy to get right and easy to score. But: merges distinctions customers care about (groceries vs. restaurants), and "other" becomes a dumping ground that hides errors.
- **Fine hierarchy (dozens of categories with sub-categories, as large enrichment providers publish)** — closest to a production system. But: far more labels to define consistently, and most of the hard cases would turn into arguments about the label, not about whether the model reads the string.
- **Middle list of 10 categories plus "unknown"** *(chosen)*: groceries, dining, coffee, transport, travel, subscriptions, shopping, utilities, health, transfers, unknown.

## Decision
The 10 categories plus "unknown" above. Judgment calls made explicitly:
- **Coffee is separate from dining.** It is a real, common boundary (Starbucks vs. a restaurant) and a useful hard case for the model.
- **Costco is groceries**, though it also sells other things. A single merchant gets a single category.
- **Peer-to-peer (Venmo, Zelle, Cash App, Apple Cash) is "transfers"**, with the platform as the merchant. These look like purchases but are money movement.
- **Bare ambiguous names are never generated** (a lone `GOOGLE`, `APPLE` or `MAX`), because no label for them would be fair.

## Why
This is the smallest list that still has meaningful hard boundaries, and every label can be defended in one sentence. It also stays close to how card reward programs group spending, which is relevant for the personal demo.

## Trade-offs accepted
- Any fixed list is arbitrary at the edges (a merchant that sells groceries and household goods gets one label). A real customer would bring their own taxonomy.
- The pipeline does not depend on this list. Changing categories means regenerating data and retraining, not rewriting code, and that is the argument to make to a customer with their own taxonomy.
