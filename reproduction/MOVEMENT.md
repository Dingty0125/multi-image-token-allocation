# How much recovery changed between two starts?

Use this fixed-panel check after verifying that two readings use the same inputs, groups, weights, grades for B and O, width and grading rule. B balances the sites and assigned sums. O moves both to the predicted side. M moves the sums alone. C moves the sites alone. See [the matched comparison](ONSET.md) and [the original questions](PAGE_ONSET.md). Run from this directory with Python 3.11 or later. The examples, summaries and linked check need only the standard library.

## Try it on two-page questions

```sh
python -BS onset_example.py --pages 7B --export P > prefix.csv
python -BS onset_example.py --pages 7B --export Q > question.csv
python -BS onset_example.py prefix.csv question.csv
python -BS movement_bounds.py --summarize prefix.csv > prefix.json
python -BS movement_bounds.py --summarize question.csv > question.json
python -BS movement_bounds.py prefix.json question.json
```

The linked step checks the input IDs, groups, width and anchor grades and gives the full transition matrix for the stored grades. It reports fractions, so multiply `changed` by 100 to get points. Here it is 4.49 points. The last step reads **only the summaries** and gives bounds in points. On the 7B example the gain is 18.22 points. The two success totals by component put movement between 4.23 and 6.95 points. Add the joint success length at each start to recover the four-state summaries.

```sh
python -BS movement_bounds.py --summarize prefix.csv --states > first.json
python -BS movement_bounds.py --summarize question.csv --states > second.json
python -BS movement_bounds.py first.json second.json
```

Now compare the lower bounds of 0.74 points from the pooled four-state totals and 4.27 with the states by component. These are minima allowed by the released quantities. They do not estimate the actual value, supply sampling intervals, or protect against changes from rerunning the reader. Full links remain preferable. A group summary can force a specific transition, especially when only one record improves. It offers no privacy guarantee.

Use `--pages Smol`, add `--exact`, or select `--photos familiar` or `--photos single` in both exports to try other stored examples. Every comparison must use one execution for both members. Never borrow the anchors from the older grid for a newer reading.

## Supply your own grades

For each start use a seven-column UTF-8 CSV with header `group,request,width,B,M,C,O`. Keep **all** records. Use trimmed, nonempty IDs, unique request IDs, one positive integer width and decimal grades in [0,1]. At each threshold in (B,O], mark M and C successful if their grade reaches the threshold. Empty intervals contribute zero. Movement is the length where either success bit changes, with simultaneous changes counted once. The mean first averages over records within each group, then equally over groups. Each group stays in the denominator even if no row improves.

When the two readings cannot be distributed together, check their agreement on identifiers, assignments, inputs and anchors at the source. Equal summary totals alone cannot establish those conditions. The JSON contains width, the `states` switch and one entry per group. Each entry carries the full group size, raw gain length and recovered lengths for M and C, including their overlap in both sums. The optional `both` is that overlap. Lengths are rational strings computed from the supplied decimals. The reporting step applies the original weights before pooling and converts final values to floats. With two summaries the width, mode, groups, sizes and gain sums must agree.

## What is known from the totals?

In a block of gain mass g, let a,b be M success at the two starts and c,d the corresponding C success. At least max(|a−b|,|c−d|) must move. The largest possible disagreement for M is min(a+b,2g−a−b). Add its C counterpart and cap at g for the upper bound. Four states give half the sum of absolute cell changes as the lower bound. For the upper bound subtract the largest positive excess of a cell's two masses over g from g, using zero if there is none. Apply each calculation to a single pooled block, or add the bounds computed separately in each group.

Each endpoint can be attained if mass can be split and reassigned freely. Integer constructions also attain the endpoints for equal-weight binary records. Intermediate integers can be impossible. With partial credit, respecting the original threshold intervals within each record may narrow the range further. For example, take one record with B=0 and O=1. M falls from 0.9 to 0.7 and C from 0.6 to 0.3. The two changes occupy disjoint intervals, giving 50 points. Both summaries in this example allow 30 to 100 under free reassignment.

## Reproduce the paper

```sh
python -BS -m analysis.movement
python -BS -m unittest discover -s tests -p 'test_movement_bounds.py'
```

The study analysis uses the linked grades to check the bounds against actual movement. It covers the four earlier binary grids, both document readers with both grades and both new photo panels. The restrictions `two` and `three` require at least that many records with positive gain within a group. The source computes eligibility from its rows, which may require information beyond the supplied lengths. Contributions from ineligible groups become zero and denominators stay fixed. The reported percentage divides a grouped lower bound by observed movement. It is undefined when there is no movement. These descriptive comparisons were developed after inspecting the document and historical data.
