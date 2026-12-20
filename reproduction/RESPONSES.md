# Comparing strings and replacing features on receipts

Run from this directory using the analysis environment in the [main guide](README.md). These commands read only the anonymous [recorded histories](HISTORIES.md) plus the preview and [menu inputs](ITEMS.md) for the last command.

```sh
python -m unittest discover -s tests -p 'test_history_strings.py'
python -m unittest discover -s tests -p 'test_feature_copies.py'
python -m analysis.history_strings
python -m analysis.feature_copies
```

## Which strings changed?

The first report is indexed by model, predicted or reversed orientation, grade, run supplying M and C, width, run defining membership, and scope. Run I is initial, II expanded and III current. Each grade uses its own gain indicators. Scopes are all, low, high, both, low only and high only. The all set repeats for each membership source so the report has a rectangular structure.

For unequal decoded strings, count M alone correct, C alone correct, both correct and both incorrect. Their sum is `different`. A change in parsed amount is counted separately. An invalid amount has a common missing code. The `clear` column excludes caps and ties in both answers and every call needed for membership. For example, only the low baseline and joint call enter membership for the low set, while both endpoints enter for low only. Run I records only first-step ties. It has no token-sequence or later-logit records. Within a request the equality codes for text can be compared across runs. A code by itself says nothing about another question.

## What is the effect of copying on the whole panel?

The second report is a retrospective check of the whole-panel counts in run III. It gives both slot orientations, both weights and both grades on each layout, on the full, outside and isolated sets of pairs. On V, the extra positions belong to the selected receipt. On U, they belong to the other receipt. A copy replaces each extra feature by an already available feature of that same receipt, preserving all positions. Donor multiplicities differ between U and V. See [the execution details](HISTORIES.md). The selected direction uses the recorded 3B preview for both sizes. Reversal flips this choice, including when the prediction was incorrect.

At each width `net` counts correct intact answers minus correct copied answers. The `reduction` subtracts the high-width effect from the low-width one. A positive reduction means the intact advantage was greater at the lower budget. It does not require an advantage at either budget. All subsets retain both sides of every comparison independently of success. Additional rows compare rotations, rank replacements and the shorter fresh prefill with the same copies.

Each distinct tied or capped call may be scored either way. For a lower endpoint, assign zero to flagged grades with positive coefficient and one to flagged grades with negative coefficient. Reverse those assignments for an upper endpoint. The four calls in the reduction are distinct. These extrema condition on the remaining grades and are attainable for each contrast separately. The minima over predicted V rows use eight settings per subset. These checks supply no adjustment for sampling variation or alternative numerical implementations. A reduction does not establish that the high-width effects vanish.
