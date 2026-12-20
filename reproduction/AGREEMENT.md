# Where does a change in ranking come from?

The two [weighting starts](PREFIX_PAIRING.md) answer different operational questions. P weights visual keys from the first visual query. Q begins at the first user-text query. A reader that reuses its two original prefix caches can evaluate M and C at Q. To ask about suffix weighting alone versus changing counts alone, compare M at Q with C at P. To examine a change in the common-mask ranking, keep all four grades and the two anchors on the same request.

## Run the example

Run in this directory with Python 3.11 or 3.12 and an unused directory name. Only the standard library is needed for these commands.

```sh
mkdir agreement-example
python -BS onset_example.py --photos familiar --export P > agreement-example/P.csv
python -BS onset_example.py --photos familiar --export Q > agreement-example/Q.csv
python -BS control_agreement.py agreement-example/P.csv agreement-example/Q.csv --exact
```

Use `single` in both exports to check the other paired photo panel, or replace `--photos familiar` by `--pages 7B` or `--pages Smol` for the document readers. For exact answer matches on documents append `--exact` to **both export commands**. On the calculator, `--exact` has a different purpose. It writes fractions as strings instead of floating-point approximations.

Both CSVs take the fields `group,request,width,B,M,C,O`. Keep all rows at one width. Request IDs must be unique and match exactly across the files. A request must have the same group and the same B and O grades in both files. Supply decimal grades in [0,1]. Use the same images, order, model, question, preview direction, rankings, reference, grading rule and execution layout. The CSVs cannot establish this provenance. The interpretation below is for native total with ordinary B and O.

## Read the result

On each gain threshold B fails and O passes. The three bits in the table give the count split, prefix weight split and suffix weight split. A one favors the predicted image. A zero gives equal totals.

| Symbol | Reading | Bits | Intervention |
| --- | --- | --- | --- |
| k | C at P | 100 | Counts |
| s | M at Q | 001 | Suffix |
| v | M at P | 011 | Prefix and suffix |
| w | C at Q | 110 | Counts and prefix |

`P` is v minus k and `Q` is s minus w. Both are M minus C. The shift subtracts P from Q. The `agree` and `differ` blocks split each total according to whether k and s have the same pass indicator. Equal indicators can include two failures or two different correct answers. The `cells` block further separates the four (k,s) cases. Only the disagreement block contributes to the isolated comparison s minus k. Its value is the 01 mass minus the 10 mass.

The `points` block averages over requests within groups, then over groups, and multiplies by 100. It uses the full denominator. Partial gain credit runs from the B score up to the O score if the latter is higher. All controls use the same thresholds. A request can contribute to both blocks. Binary data with equal group sizes also give `counts` in unit requests.

In Familiar there are 131 gains among 1,088 requests. The two isolated changes agree on 89. On those gains P and Q contribute −45 and +43. The other 42 give −14 and −3. All gains together give −59 and +40. The direct isolated comparison is 17 minus 25, or −8. Its sampling interval includes zero. The observed Q lead of 40 over all 131 gains therefore cannot select the better isolated change.

## What could be recovered from summaries alone?

All three calculations below keep the gain mass G and control pass totals K, S, V and W **on gains**. Intersections also refer to these same gains.

- `marginal_bounds` uses those five totals. It does not fix the size of the disagreement block.
- `bounds` additionally fixes that size, equivalently the full (k,s) table.
- `pair_bounds` uses all six pairwise tables for k, s, v and w. The 11 cell of (k,s) and the five entries in `intersections` give all six joint success counts.

These are sharp individual endpoints given only the indicated information. For `counts` the atoms are equal-size integers. For `points` mass is freely divisible. Fixed records, indivisible unequal weights, the common thresholds of a particular set of requests or model constraints can narrow the ranges. Endpoints for different targets need not hold in the same completion. They are unrelated to resampling intervals and to the separate check that changes marked grades.

With only the five totals and the disagreement size r, one further count per combined control suffices for the exact split. Save how often each of v,w passes on disagreements. Subtract the 10 mass from the v count for P on disagreements. Subtract the w count from the 01 mass for Q there. The agreement terms follow by subtraction. For other questions such as the number of direct switches, retain the complete linked table or the grades.

## Verify the records

With the [analysis dependencies](README.md) installed, run `python -B -m analysis.agreement` here. This covers the two earlier photo panels, two cues, four wordings on the same one-cue pairs and both original page graders for each reader. The four prompts share requests. The page analysis averages within each of 173 components before averaging the components.

For every photo layout the analysis allows either grade for each distinct selected call with a tied top score at any active decision or no stop in 24 decisions. A stop at decision 24 alone does not count. It keeps the preview fixed and shares each duplicated anchor. It recomputes eligibility, agreement and both levels on every completion of each request. The flag check cannot be reconstructed from the seven-column CSVs alone. A positive minimum for both the total shift and agreement minus disagreement implies that agreement contributes more than half the positive shift under this regrading rule. This is retrospective accounting. It introduces no sampling test.

`pair_limits.py` implements the six-pair calculation from summary values alone. Its `projections` function takes the four k,s cell sizes in order 00, 01, 10, 11, then V, W, KV, SV, KW, SW and VW. The last five inputs are intersections. It returns the attainable endpoints of the two triple intersections KSV and KSW, their sum and their difference. Set `counts=True` for unit counts. For the pooled 7B receipt example, substitute B, O, M and C respectively for k, s, v and w over all requests. The ordinary gain contrast then equals OM minus OC minus the difference of the triple intersections. The tests check all 24 pooled and per-group receipt rows against a separate enumeration.

```sh
python -B -m unittest discover -s tests -p 'test_*agreement*.py'
python -B -m unittest discover -s tests -p 'test_pair_limits.py'
```
