# What ordinary allocation measurements can identify

These examples are exact finite calculations for a static scalar attention head. The query, keys, value at each rank, and two priority lists do not change when a prefix length changes. Each exponentiated logit is positive and known. All nonvisual numerator and denominator terms are known. The observer sees exact real head outputs. In the trained readers a different set of retained positions can change contextual states and later queries. Use the experimental four readings directly on those readers.

## Recompute

The commands below use the standard library, including rational arithmetic. The four-width test checks the joint effect of measuring all feasible multiples of eight. The tests include unequal positive weights and a fixed nonvisual term.

```sh
python -m controls.curves
python -m controls.four_widths --step 12 --sweeps
python -m unittest discover -s tests -p test_four_widths.py
python -m controls.sweep_width --step 12
python -m unittest discover -s tests -p test_sweep_width.py
```

The step h is a positive integer. The number N of available positions per image is 32h. The four retained totals are 8h, 16h, 24h and 32h. Of the four controls, C and O give the first source more physical positions, while M and O give it the larger nominal count. Realized attention mass also depends on the logits. The [four readings](PROTOCOL.md) use the native coefficient total. The initial ordinary observations consist of every split of each total and the dense input with N positions from each image.

## A single transcript with every possible sequence of preferences

For h equal to 12 there are 965 ordinary observations per example. The construction uses two equally weighted examples, uniform attention and a binary grade of one for a positive scalar. The ordinary response increases strictly with the first source's fraction at each measured width. B always scores zero on average and O one half.

The construction supplies 16 pairs of value lists per example. The ordinary outputs agree exactly across all 16 alternatives for that example. The known queries and keys also agree. Pair the alternatives independently between the two examples. In the 256 possible settings, the signs of the four **aggregate grade differences** M minus C cover all 81 combinations of negative, zero and positive. There are no ties at the binary decision threshold on the four conditions. This is a constructed witness. It gives no probability that such a sequence occurs on a trained model.

## Recovering scalar outputs

Multiply each ordinary observation by its known normalizer and subtract the nonvisual contribution. The result is the sum of the two retained cumulative numerators. Connect those two prefix lengths in a bipartite graph. Each disconnected component permits a change by a constant on the left and its negative on the right, except where a zero-length prefix anchors the constant. The graph solver estimates all compatible prefix sums.

For the four measured widths, the unanchored constants are indexed by the nonzero residues modulo 8h. At h equal to 12 there are 95. Only four independent directions remain in the vector of four **scalar output differences** M minus C. Reading four more ordinary splits at total 180 determines both crossed outputs at all four widths.

| First source | Second source | Linked residues modulo 96 |
|---:|---:|---|
| 48 | 132 | 48 and 60 |
| 60 | 120 | 60 and 72 |
| 72 | 108 | 72 and 84 |
| 84 | 96 | 84 and 0 |

For a single input, fewer than four additional scalar observations affine in unknown values cannot always recover that real vector. Four such measurements count scalar responses. Batched or vector observations can supply multiple scalars in one call.

The optional sweep test checks each extra total from 95 through 384 separately. Of the 290 possibilities, 253 determine all four differences. The remaining 37 are the multiples of eight. A separate regression test includes **every** feasible nonempty split with a total divisible by eight, even above 384. Across 18,528 measurements only one direction remains unknown in the four differences. It affects the first and third budgets. One more reading at 84 and 96 then determines the entire vector. The statement about 81 grade sequences uses only the four original full sweeps and the dense observation.

## Choosing the extra widths

For an extra complete sweep at total S between 1 and twice N, let T be the lesser of S and 2N minus S. Include all feasible splits. If T is at least 8h, check whether the greatest common divisor of T and 8h divides h. For smaller T check whether 8h minus T divides h. The four scalar differences can be recovered exactly when this test succeeds. Requiring both sources in each extra reading also excludes all S up to and including 8h.

At h equal to 12, 516 of the 768 candidate totals succeed with endpoints allowed, and 510 succeed with two nonempty sources. The first successful complete sweeps have widths 84 and 97 respectively. Restricting the extra observations to **four** requires a wider common total when both sources must be present. The table gives minimum costs for additional ordinary observations in the stated classes. Only the extra retained positions are counted.

| Conditions | Extra splits | Sum of positions |
|---|---|---:|
| Endpoints allowed | (0,12) (0,24) (0,36) (0,48) | 120 |
| Common total, endpoints allowed | (48,36) (60,24) (72,12) (84,0) | 336 |
| Two sources, four readings at a common total | (60,48) (72,36) (84,24) (96,12) | 432 |
| Two sources, four readings | (96,12) (48,12) (48,24) (60,12) | 312 |
| Two sources, any number of readings | (1,96) (1,12) (1,24) (1,36) (1,48) | 221 |

All designs start with the same four full sweeps and the dense input, including the one-source splits at the original widths. For a split (i,k), connect i modulo 8h to minus k modulo 8h. Recovery requires connecting 4h, 5h, 6h and 7h to 0. A tree with four edges must use exactly those five vertices. One additional edge permits an intermediate vertex at residue 1. This lowers the cost of reaching all four targets from the empty prefix. The optional cost check enumerates possible split costs and solves the minimum-weight tree problem with and without intermediate vertices. The comparisons measure retained positions in the mathematical examples. They do not predict latency.

## A lower position count with one weighted reading

Here both prefixes must be nonempty in every extra query. Allow an additional kind of scalar reading, multiplying the first image's weights by two and renormalizing. All details of the static observation model and the initial four sweeps stay the same. Each new measurement, even a repeated split, incurs its full position count.

| Extra scalar limit | Ordinary minimum | Minimum with one reweighted probe allowed |
|---:|---:|---:|
| 4 | 312 | 264 |
| 5 | 221 | 137 |
| 6 or more | 221 | 128 |

At h equal to 12, read the split (1,1) twice, once ordinarily and once with the multiplier. Both scalar outputs have known denominators. These constrain two missing offsets by both equality and a two-to-one relation, forcing both differences to zero. The four ordinary splits (1,12), (1,24), (1,36) and (1,48) now fix the four target offsets. The total charge is 128. If the implementation only supports ordinary splits, the 221-position design above still applies.

```sh
python -m controls.probe_price --step 12
python -m controls.probe_audit --through 7
python -m unittest discover -s tests -p test_probe_price.py
```

The planner accepts any nonempty set of nonzero target residues. It tests at most four vertex sets obtained by optionally adding the two extreme nonzero residues. Each query returned by `plan` consists of two lengths and two multipliers. The weighted solution needs at most one nonunit multiplier. The independent small-graph check enumerates the cheapest edge orientations and all multisets up to the dimension of the unresolved prefix sums. It allows recovery in any cyclic component for the weighted lower bound. The tests then check the actual returned measurements by solving for the requested rows in exact arithmetic. A position count for these probes is meaningful only under the specified access to static scalar observations.
