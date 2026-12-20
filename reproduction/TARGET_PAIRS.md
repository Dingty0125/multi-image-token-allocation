# When is a correction repeated?

A two-image question can identify the same intended photo through the presence of one object or the absence of another. A separate check keeps the instruction and swaps the two images. We can require the allocator and control to be right twice in either comparison. We also have to decide whether the original equal split must have failed once or twice.

Run from this directory with Python 3.10 or newer. These checks use only the standard library and the anonymous records. No model call or download is needed.

```sh
python -BS paired_targets.py
python -BS paired_targets.py --panel familiar --order
python -BS paired_targets.py --panel single --order --exchange
python -BS paired_targets.py --panel two --export > paired.csv
python -BS paired_targets.py --csv paired.csv
python -BS -m analysis.target_pairs
python -BS -m analysis.target_crossing
```

## Read the example

The first command holds each ordered display and intended target fixed on the Two cues panel. It matches 904 pairs of descriptions from 226 original pairs of photographs. Each of the 1,808 individual requests appears once. Let B be equal splitting and O ordinary reallocation. M redistributes nominal weights on B's sites and C uses O's sites with balanced nominal weights. All weighted queries use uniform division by the final retained count. Subscripts P and Q identify the first visual token and first user-text token. For the underlying measurements see [both starts](PHOTO_MATCH.md), [the full design](FACTOR.md) and [matching totals](PREFIX_PAIRING.md).

An arm succeeds on a match when it gets both replies right. Keep every control grade and that rule unchanged. Select matches in either of two ways.

| Rule | B | O | Eligible | M at P | C at P | M at Q | C at Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Repeated error | Both wrong | Both right | 38 | 6 | 25 | 11 | 15 |
| Extra | One wrong | Both right | 104 | 53 | 83 | 95 | 26 |
| Joint task | At least one wrong | Both right | 142 | 59 | 108 | 106 | 41 |

The first two rows partition the last. P and Q in the output subtract C from M at the same start. X compares M at Q to C at P. It uses a balanced nominal prefix in both readings. In the example Q changes from −4 to +65. X goes from −14 to −2. They answer different questions. On Familiar, Q is +9 and +35. Treat these as retrospective counts on constructed prompts.

For each target there are four calls per reading. Match the two descriptions inside each display (W) or the two displays within each description (D). On the 452 Two cues targets, D minus W for the signed Q count gives +16 on repeated errors and −12 on the joint task. There are 904 matches under either pairing. No call was regenerated. Reuse each grade in both matchings. Originals and replays share the same physical outputs. The Single panel has only one cue. Its two polarities refer to different photos, so only D applies.

## Check new grades

Use `--csv` for pairs already matched on the intended target. Use this exact header.

```csv
group,target,version,B,O,MP,CP,MQ,CQ
17,q1,A,0,1,0,1,1,0
17,q1,B,0,1,0,1,1,0
17,q2,A,0,1,0,1,1,0
17,q2,B,1,1,1,1,1,0*
```

Use one A and one B row per (group, target), where target is a unique identifier for the match within that group. Group is the original photo pair. In W, A requests presence and B requests absence using the other cue. In D, A and B designate display orders. Each of the six grade columns must be 0 or 1. An optional star marks a grade that is free in the sensitivity calculation. In the photo records this rule marks an active tie or reaching the cap without stopping. All 401 marks on the selected six readings across the three panels are ties. No prompt, correct slot or reference is required for this analysis. You must ensure equivalent targets and grading upstream. Keep disjoint calls across matches.

The command reports signed counts. A match on a repeated error contributes its whole difference. An extra match contributes the same difference times a sensitivity weight in [0,1]. Each term has one of five forms, namely −1, minus the weight, zero, the weight, or 1. Their order is fixed. Thus the minimum over completions for one two-control contrast joins the two endpoint minima linearly. The maximum works the same way. At Q on Two cues the observed zero is 4/69. Under grade uncertainty the earliest and latest possible zeros are 1/73 and 9/61. These statements use a common denominator. They do not apply to ratios per eligible gain, the difference of two contrasts or arbitrary continuous scores.

## Read the full output

Use `--json` to retain the fixed policy's entire report. The two analysis modules additionally replay the archived choices and check the exchanged physical layout. In the first report, keys select panel, matching (`word` or `order`), `policies`, then `own`, `first`, `second` or `either`. Own uses the original predictions. The next two reuse the first or second version's selected photo for both. Either allows one common photo per match from these two choices. It gives bounds, with no unique observed policy when multiple routes exist. All alternative responses come from the same batch with both directions. The direction is derived solely from each cue's two preview scores. The occurrence of errors is checked with annotations after prediction.

* In `rows`, repeated, extra and joint count matches. A, B and pooled breakdowns count original requests. Here B as a version label differs from B as an arm. The `other11` cell requires the alternate description to pass both anchors. The less restrictive `other_right` requires it to pass only the equal-split check and allows either O grade. The suffixes 00 and 10 give the other B,O outcomes on nonshared gains. D as a statistic in a row means Q minus P.
* `fixed` uses stored grades. `free` recomputes membership and the contrast at every admissible local assignment. The endpoints apply separately to each quantity. `drops` counts the fewest complete original photo pairs whose deletion can remove a forced strict sign. Zero means there was no forced sign, null that a nonempty residual cannot remove it. No confidence interval or p-value is attached to these post hoc checks.
* At `cross`, D minus W instead compares the two matchings on exactly the same calls. Here `either` shares the same choice within each displayed pair of descriptions, carrying that assignment to D. It differs from a D-only replay with a common direction across orders. The second module also evaluates one physical photo for all four requests of that target. Translate the chosen slot under order reversal.
* The crossing of the two matching curves needs coupled four-call assignments. Evaluate a proposed weight by taking the minimum or maximum of the paired difference on each target and summing. If the endpoint signs are forced and opposite, the smallest and largest zeros follow by moving the trial weight to the exact zero of the optimizing line. Each returned witness records the multiplicities, local sets and selected endpoint pairs. The tests enumerate reachable aggregate pairs independently.

This comparison keeps recorded choices and mistakes in the original analysis. The alternate descriptions were built using annotated object categories. They can differ in difficulty, vocabulary and how well the cues apply. Pairing orders changes the visual sequence. Sharing a direction across versions is a stress test with additional instructions available. The results do not isolate a linguistic cause or certify that a trained model has recovered missing visual evidence.

## Sensitivity to the original groups

From this directory run `python -BS -m analysis.target_resampling`. It prints a JSON object for the original predictions only. The two stored layouts must agree. `panels` indexes Familiar, Single and Two cues by `familiar`, `single` and `two`. `word` and `order` are W and D. `linked` subtracts W from D at Q. The suffixes P, Q and X mean PP, QQ and QP above. For example, look up `panels.two.word["repeated.Q"]`. Its recorded histogram gives the number of photo pairs contributing each signed score, including 208 zeros. There are 11 negative ones and seven positive ones.

Each resample draws as many whole original photo pairs with replacement as there were in the panel. Draws are uniform. Each group retains all its questions, matches and shared assignments, even when drawn repeatedly. With n groups, the integer `total` equals n to the power n. The distribution is the nth power of the histogram as a polynomial with exponents equal to the group's signed score. The calculations use exact integers. To rerun a separate check using ordinary convolution, run `python -BS -m unittest discover -s tests -p test_target_resampling.py`.

* In `recorded`, the radius is the least integer r covering 95% of that distribution around the recorded sum s. Counts `below` and `through` refer to absolute deviations below r and at most r. The resulting s ± r is a single empirical check. For the example it is −4 ± 8.
* `lower` uses the least feasible value per group, `upper` the greatest. Each completion reuses a grade across the two scoring rules and the two matchings. For the linked extra count subtract repeated from joint within each completion before taking any extrema. Nonnegative group multiplicities make these choices sharp for each scalar even if a group is drawn more than once. There is no claim of a common completion attaining endpoints for several scalars.
* `upper.negative / total` is the fraction of draws with a strict negative sign under every allowed grading. `lower.positive / total` is the counterpart for a positive sign. A tie satisfies neither. For the example these are 54.79% and 1.04%.

For `simultaneous` use one vector of resampling multiplicities per panel, shared across all comparisons. The event requires a negative PP and positive QQ for every available panel and matching, for every allowed grading. There are five comparisons and ten signs per rule. Bound the probability below by subtracting the sum of all failure probabilities from one, clipped at zero. The smallest marginal probability bounds it above. This union bound needs no independence. The lower bounds are above 99.5% on the joint task and 99.23% on the extra set. For repeated errors the upper bound is below 1.04%. All of these frequencies describe the specified empirical resampling law. The simultaneous summary followed inspection of the individual rates. These are retrospective checks on the three panels, with no selection adjustment and no estimate of the probability of replicating on new data.
