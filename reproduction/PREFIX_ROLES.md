# Which prefix queries use the visual weights?

Two implementations can retain the same sites and apply the same attention offsets during the question and answer, yet differ earlier in the decoder. This follow-up uses [the two matched panels](PHOTO_MATCH.md). It reuses all 293 photo pairs, including preview errors. The earlier grades motivated the four interventions. All new gains and effects use fresh grades in the same 22-row computation.

## Quick check on a CPU

Run these commands from `reproduction/` with Python 3.11 or 3.12. Both use only the standard library. The grade replay and CSV export commands require both completed four-mask files listed below and the earlier matched preview records. With only your own files, go directly to [the CSV interface](#compare-grades-from-another-reader). The two-reader example requires no data.

~~~sh
python -BS role_example.py
python -BS -m analysis.role_witness
~~~

The example recomputes the choices for both panels from the isolated preview logits before loading any grade. For each request it selects ten binary grades. On requests where B fails and O succeeds, it counts the successes of M and C under each mask. The final column is 100 times M minus C on those gains, divided by **all requests**. Use `--json` to see both layouts and the joint cells on gains. One record per request enters the main estimate.

The second program is an exact mathematical example. Its two readers share all hidden states for each input and mask. At both endpoints P and Q all corresponding two-logit vectors match. Changing one output coefficient flips the winner on both mixed masks. The example uses constant features within each image, uniform base attention logits, role indicators and one question token. It makes no prediction about a trained reader.

## Mask definitions

| Mask | Visual queries in the prefix | Other prefix queries | Question and generated text |
| --- | --- | --- | --- |
| P | Weighted | Weighted | Weighted |
| V | Weighted | Unchanged | Weighted |
| D | Unchanged | Weighted | Weighted |
| Q | Unchanged | Unchanged | Weighted |

A weighted query adds log(s/k) to its scaled attention logit for each visible retained visual key on the left image. It uses the complementary ratio (288−s)/(288−k) on the right. Here k is a physical site count and s an assigned weight sum. Nonvisual keys have zero offset. The causal mask always applies. The treatment specifies the direct query rows. A changed hidden state can influence later queries of both kinds.

The two anonymous files required for the replay in `data/prefix_roles/` use the same request order as the earlier matched panel files.

| Worker | Panel | Pairs | Requests | Prior file |
| --- | --- | ---: | ---: | --- |
| qrseen7 | Familiar | 136 | 1,088 | fmseen7 |
| qrnew7 | Single | 157 | 628 | fmnew7 |


Each packet gives the rows in canonical order. The first sixteen use contiguous four-row blocks P, V, D, Q. Each block contains M for the left prediction, C for the left, M for the right and C for the right. The corresponding (k,s) values are (144,252), (252,144), (144,36) and (36,144). Rows 16–18 and 19–21 in zero-based indexing are two copies of the diagonals (36,36), (144,144), (252,252). The middle entry is B. The first and last entries are O for the right and left predictions. Use only the first copy.

The printed `changed` check in `role_example.py` counts requests with any different selected grade after permutation. The full analysis also checks every unselected grade. Four digits index each joint cell, one per P,V,D,Q in that order. In any digit 0 means neither control recovered the gain, 1 C alone, 2 M alone and 3 both. For instance, 1122 means that P and V give C alone while D and Q give M alone.

## Check the actual attention bias

Can the recorded bias distinguish the four implementations? Use one head in one layer on one request, with the actual retained sequence and its assigned weights. Run `python -BS role_mask.py --example` for a seven-query case with a unique V match. For your own data, put the following object in a file and run `python -BS role_mask.py --input bias.json`.

~~~json
{
  "tokens": "NLNNRNS",
  "weights": [1.5, 0.5],
  "mask": [
    [0],
    [0, 0.4054651081],
    [0, 0, 0],
    [0, 0, 0, 0],
    [0, 0.4054651081, 0, 0, -0.6931471806],
    [0, 0, 0, 0, 0, 0],
    [0, 0.4054651081, 0, 0, -0.6931471806, 0, 0]
  ]
}
~~~

* Mark retained left and right sites L and R. N denotes every other prefix token, including nonvisual tokens before either image. Mark all remaining question and generation positions S. Supply both **assigned sums** in left, right order. The checker infers the retained counts from the labels. The sums may differ from the physical counts.
* Record the additive attention bias in natural-log units **before softmax**. If necessary subtract the scaled attention logits with the same query and key tensors before applying the offsets. Subtract any separate position bias. Subtracting logits from two different runs need not give the applied biases. Earlier interventions can change both tensors.
* Supply the queries of a full causal sequence in order, including those used to build any reused prefix. At zero-based row i include all i+1 visible keys, including self. Omit trailing future entries or set them to JSON `null`. In Python, `inspect_mask(tokens, weights, mask, tol=1e-6)` also accepts an iterator of list rows with future entries set to negative infinity. When concatenating cached passes keep the columns in global causal order. Remove padding. Use this check only with full causal attention and no skipped keys.
* For each candidate subtract its predicted offsets. The largest absolute disagreement between two relative key scores in a row equals the range of the remaining values. A constant shift of the entire row is immaterial. `max_pair_error` takes the maximum across rows and `first_mismatch` gives the first zero-based row strictly above `--tol` for each candidate. Use a tolerance appropriate to the recorded precision. The default suits the small float32 example. The check works on binary64 values. Integer inputs must convert exactly. JSON fractions and exponents round to binary64, and the parser rejects overflow or a nonzero value rounding to zero. The tool forms the residual ranges and compares them with the inclusive tolerance using exact arithmetic on these represented values and the computed binary64 logarithms. The CLI takes a finite nonnegative ASCII decimal tolerance, with optional exponent, no underscores or whitespace. Maximum errors in the output are rounded back to binary64. A maximum that overflows on conversion is printed as JSON null and still fails the tolerance check. Use the match list for boundary decisions. Use unshifted biases when logging large row constants would erase key differences.
* A nonempty `compatible` list returns status 0. More than one match means the observations and tolerance leave ambiguity. For example, when all multipliers equal one the same valid bias matches P, V, D and Q. No match returns status 1. A final question row missing its required bias can reject all four. Malformed files return status 2.

Check each distinct mask used across layers, heads and decoding steps. A match tests these recorded offsets given the supplied token labels and weights. It cannot certify that the kernel used them, that positions or caches agree across runs, or that either image determined an answer. The full measurement program checks the canonical bias arrays, positions, duplicate controls and cache behavior separately.

## Compare grades from another reader

Run `python -BS role_compare.py P.csv V.csv D.csv Q.csv` with four UTF-8 CSV files in that order. Use all seven column names. Columns can be reordered. The canonical header is `group,request,width,B,M,C,O`. Each row contains a group identifier, unique request identifier, positive integer width and four grades in the unit interval. Use nonempty identifiers with no leading or trailing spaces. Grades are finite decimal numbers. Computations on the supplied decimals are exact. Keep the entire request set. The order of rows may differ between files. A larger grade must indicate better performance.

To try the interface on the Familiar records, create an empty working directory and run these commands from the reproduction root.

~~~sh
mkdir -p work
for role in P V D Q
do
    python -BS role_example.py --export familiar "$role" > "work/first-$role.csv"
    python -BS role_example.py --export familiar "$role" --exchange > "work/swap-$role.csv"
done
python -BS role_compare.py work/first-P.csv work/first-V.csv work/first-D.csv work/first-Q.csv
~~~

Switch `familiar` to `single` for the second panel. To require exact agreement on all selected grades, add `--exchange work/swap-P.csv work/swap-V.csv work/swap-D.csv work/swap-Q.csv` to the last command. If this fails, inspect each layout separately and keep the discrepancy visible. Use separate files for the two layouts. The comparison verifies equality of supplied grades and identifiers only. It cannot show that the experiments were run independently. Default output rounds to floating point. Use `--exact` for rational point values as strings, especially for small differences. A nonzero output below floating-point range requires that option. The decimal parser rejects precision at or above Python's integer digit limit, using the interpreter default if that limit was disabled.

The program verifies identifiers, groups, widths and anchor grades. For your own data, separately check that these rows used identical questions, features, rankings, decisions, positions, grading and batch construction for a given arm. A match of grades alone cannot establish this. Each group receives equal weight. Each request has equal weight within its group. The reported levels and differences use points over the entire sample. The joint table and movement partition only the gain mass. For partial credit, a request contributes at thresholds above B and at or below O. A control recovers each threshold at or below its own grade. For example, moving from 0.25 to 1 gives 0.75 gain. A control graded 0.50 recovers 0.25 of it.

Read `overall` as M minus C over all scored requests, `levels` and `contrasts` as the contribution from gains, and `outside` as the remainder. Each includes the full group denominator. For binary data the remainder counts only requests outside the corrections. With partial credit it also includes the parts of a corrected request below or above its interval of gain. A positive overall value can coexist with a negative recovery value. An exact zero on either question is a tie in that comparison.

This file interface reports fixed-record quantities. The simultaneous family and arbitrary regrading bounds below require the separate panel and flag information in the anonymous score exports.

## Simultaneous comparison

With the NumPy environment in [README.md](README.md), run the following.

~~~sh
python -m analysis.prefix_roles
python -m unittest discover -s tests -p 'test_prefix*.py'
python -m unittest discover -s tests -p 'test_role*.py'
~~~

* The four levels measure the signed difference in recovery on shared B-to-O gains, in points over all requests. Each image pair has equal weight in its panel. Q minus V and D minus P remove the direct offsets on visual queries, holding delimiter treatment fixed. Q minus D and V minus P remove those on delimiter queries, holding visual treatment fixed. The contrasts add to Q minus P along either path.
* Use one maximum across all sixteen terms. In Familiar then Single order draw 100,000 whole-pair bootstrap replicates with PCG64 seeded at 261423. Use the 95,000th ordered absolute standardized maximum, with bootstrap standard deviations using divisor 99,999. Squared quantities and comparisons with the cutoffs use exact fractions. A constant column has no interval and cannot establish a required inequality.
* The visual pattern requires negative P and V, positive D and Q, and both Q minus V and D minus P greater than two points. The delimiter pattern interchanges V and D throughout. Each condition applies at the relevant simultaneous endpoint and to the adverse endpoint of each fixed-input range in both layouts. All designated grades and gains must agree on exchange. Both panels must pass the same rule. `common` records the decision for each pattern. `other` denotes the delimiter pattern.
* For the fixed-input ranges, `first` marks a tied top pair at the first token, `tie` includes all active steps, and `cap` marks reaching decision 24 without a stop. Let each selected grade marked by any tie or cap take either binary value. Recompute eligibility and all contrasts using each anchor just once per request. The bounds optimize each column separately. They do not quantify sampling uncertainty.
* For requests with a different cell at P and Q, `changes.visual` counts V=P and D=Q in recovery cells, `other` counts the converse and `rest` counts all remaining outcomes. On unchanged endpoints, `stable` counts departures by V, D and either. These assignments concern individual requests. They can differ from the pattern of the aggregate contrasts.
* The new `preview_logits` contain both Yes and No on each candidate. Compare these four scores once per displayed cue against the earlier `prior` or `single` arrays, even when all margins agree. `score_changes` counts requests with any changed margin. `choice_changes` counts changes in the selected image. Both clauses reuse the same preview. Every result still uses the original direction.
* `repeat` compares all 22 positions across layouts and `history` compares 14 shared positions against the earlier 18-row batch. The earlier results cannot substitute for any new control or gain. Treat changes between batch shapes separately.

In `role_compare.py`, `same.V`, `same.D` and `same.either_departs` give the weighted gain points on which V, D or either leaves a common P and Q cell. In the full binary comparison the corresponding fields under `stable` are counts. Tests using simulated mixed grades exercise these paths independently of data replay.

The calibrated family and two-point requirement were chosen after seeing the preceding two-mask results, before the new four-mask evaluation. This is a follow-up on the same panels. The disjoint second panel in [the earlier test](PHOTO_MATCH.md) does not supply a fresh replication for this extension.

## Additional retrospective check

We examined the P and V success totals after seeing the 22-row outcomes. These two modes begin at the same query. In P three delimiter queries also apply the offsets. Only these three rows of the direct bias change. The effect can propagate to other positions. Run `python -m analysis.role_totals` in the NumPy environment to reconstruct every count and bound. For other inputs use `--data PATH` as for the four-mask computation below.

| Panel | Requests | Gains | All P → V | Gains P → V | Remaining P → V |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1,088 | 131 | −28 → +71 | −60 → −8 | +32 → +79 |
| Single | 628 | 88 | −20 → +29 | −44 → −14 | +24 → +43 |

The signed counts are M minus C. M becomes the overall winner in both panels while C continues to recover more gains. This holds on both recorded layouts and after arbitrary reassignment of any selected tied or capped grades. For the latter, re-evaluate B and O once per completion of the ten grades and take the difference between masks within each completion. Optimize each output separately. The columns add for any single completion. The lower endpoints need not add, and likewise for the upper endpoints. The Single change outside gains ranges from −6 to +48. These ranges concern the supplied questions. This retrospective partition adds no inference to the simultaneous comparison above.

## Regenerate from source assets

Follow [the inference setup](RERUN.md) and [the matched photo guide](PHOTO_MATCH.md#regenerate-from-source-assets) for public data, models and indices. The scheduler below prints a plan by default. It reuses completed, verified dependencies in the work directory. The first run command stops after the new calibration job and its prerequisites. Check memory and the calibration replay before attempting both panels. The original calibration used one pair and repeated both layouts. A random reader with CUDA disabled tests only implementation details. Its synthetic vocabulary must match the contiguous tokenizer IDs to avoid predicting an unmapped padding row.

~~~sh
python -m rerun.jobs qrnew7
python -m rerun.jobs qrsm7 --work work --run
python -m rerun.prefix_roles qrsm7 --work work
python -m rerun.jobs qrnew7 --work work --run
python -m rerun.check_role_tokens --work work qrsm7 qrseen7 qrnew7
python -m rerun.prefix_roles qrseen7 --work work --require-identical
python -m rerun.prefix_roles qrnew7 --work work --require-identical
~~~

The last two checks demand identical numerical exports. For new measurements, replace `--require-identical` with `--save PATH/prefix_roles/qrseen7.json.gz` or the analogous path for qrnew7. Under the same root regenerate the matched pair files and `preview.json.gz` in `PATH/photo_match/`. Use `python -BS role_example.py --data PATH` and `python -m analysis.prefix_roles --data PATH`. The modules verify the order and agreement with the corresponding archived or regenerated control grids. Keep a consistent execution history within each comparison.
