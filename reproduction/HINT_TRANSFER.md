# Changing the word on the same corrections

In the analysis environment from the reproduction directory, run

```sh
python -B -m analysis.hint_transfer
python -B -m unittest discover -s tests -p test_hint_transfer.py
```

This is a retrospective lookup on [the one-word panel](HINT.md) with the original 7B reader, 174 photo pairs, 696 requests and all 16 preview errors. There are no extra generations. The original ten comparisons use each wording's own gain set. This analysis asks which alternatives get the *same* corrections right. No new primary test is implied.

## Reproduce one row

For each record in `data/hint/hteval7.json.gz`, both layouts have the original 18 grades, any-step ties and caps. Collapse diagonals only after checking agreement. Recompute the slot by comparing the two preview scores with the sign of the original cue. First slot wins ties. Use it to select the allocation on every text. The index within the group of four strings is 0 for U (no field), 1 for N (unknown), 2 plus the slot for A (named) and 3 minus the slot for X (opposite). The slot is zero-based. All four prompts retain the selection clause. The target never replaces the preview result.

For each source text take its 000=0 and 111=1 mask and freeze this mask. On N there are 84 such requests, none with preview errors. Evaluate every text against that mask. For A the 001 and 110 columns give 65 and 51. Thus on the same 84 requests the QQ difference is +14. It combines +5 on the 42 retained and +9 on the 42 departures. The 60 gains at A instead give +11, combining the same +5 with +6 on 18 arrivals. On the 38 departures where B at A succeeds, the original neutral QQ net is 33 minus 16. It is −1 on the other four. This explains 17 of the neutral net 23 on requests also solved by naming the prediction alone.

## How to read the output

Both layout keys repeat the full result after changing physical block order. The estimates agree. For each text the eight columns use binary count, prefix, suffix order. PP is 011 minus 100, QQ is 001 minus 110, QP is 001 minus 100 and shift is QQ minus PP.

* `frozen` crosses the four source gain sets with four target texts. For each entry `answers` gives the levels and signed counts. `changes` subtracts the source reading. The baseline minus itself is always zero.
* `partitions` gives the N and A intersections, B(A) split on N gains and on departures, and N gains by preview correctness. No choice uses the reference to route a reading.
* `N_MQ_CQ_A_B` indexes the eight binary outcomes by neutral M at Q, neutral C at Q, then named B. `MQ_against_named_B` uses the order 00, 01, 10, 11 on M then B. On N gains, neutral M at Q and named B have 33 common successes, 24 for M alone and five for B alone. Named M at Q preserves all 38 observed successes of named B and adds 27.
* `named.frozen` keeps N membership fixed. `named.reselect` allows flagged original N anchors to change membership. Each triple is observed, minimum, maximum. Marked grades may take either binary value. A row is counted only once per comparison. The source N anchors and the A outcomes use disjoint calls, so the current request's extremes range over the product of feasible membership and outcome. Use both ends of each interval for signed outcomes, including zero when eligible status can switch off. Summing extrema over requests is exact for one scalar at a time. Do not assume all extrema are attained together.
* `empirical` keeps N eligibility fixed. It resamples 174 whole photo pairs with replacement. Each sampled group contributes the sum over all four requests, including zeros. The integer-power method in [the matched task](TARGET_PAIRS.md) counts the exact empirical distribution of each scalar. The reported radius is the smallest integer covering 95% of the mass around the observed total for that scalar. The negative and positive columns count draws with the sum of group maxima below zero or the sum of group minima above zero respectively. Use the total 174 raised to power 174. Duplicates reuse the same grades. The probabilities refer only to this empirical law with no adjustment for selecting a comparison.

The original comparison, the replacement decision and a change of wording have different denominators and assumptions. A response to explicit advice can depend on how the text is rendered. No inference about latency, causal contribution of a choice, correctness on unseen inputs or effects on preview errors follows from the 84 gains.
