# Does moving sites help at fixed nominal sums?

Two photographs supply 384 sites each. Keep 288. The preview selects a photograph from its two scores before any reference is opened. Every row uses this prediction, including routing mistakes. The first number in each column refers to the predicted image. The other image gets the complement to 288.

| Reading | Sites | Nominal prefix sum | Nominal suffix sum |
|---|---:|---:|---:|
| 000 | 144 | 144 | 144 |
| 001 | 144 | 144 | 252 |
| Keep | 144 | 144 | 288 |
| 100 | 252 | 144 | 144 |
| 101 | 252 | 144 | 252 |
| X | 252 | 144 | 288 |
| 111 | 252 | 252 | 252 |
| Z | 252 | 252 | 288 |

For each visual key multiply the exponentiated pre-bias logit by its image's nominal sum divided by the number of retained keys on that image. A zero blocks direct suffix access. Previous visual context can still influence other keys. The prefix remains causal. Nominal sums are defined over the full retained image even where some of the keys are causally masked. Fixing the sums allows features, prefix states, individual key multipliers and attention probabilities to vary with site selection.

## Recreate the comparison on CPU

Run from the reproduction directory with Python 3.11 or 3.12. These commands use only the standard library and the local records.

~~~sh
python -BS matched_sites.py
python -BS matched_sites.py --panel pool --json
python -BS matched_sites.py --panel evaluation --export
python -BS -m analysis.matched_s
python -BS -m unittest discover -s tests -p 'test_matched_s.py'
~~~

The quick command reconstructs the two preview decisions per score pair in an isolated process. It checks both orientations and prints one row per policy followed by four differences. Choose `familiar`, `single`, `two`, `U`, `evaluation` or `pool` with `--panel`. Evaluation excludes the 136 pairs on which the previous [menu](SUFFIX_MENU.md) selected Keep. The evaluation photos are disjoint from Familiar. Earlier outcomes on them were known when we planned this test. The fixed value 288 is not tuned again. Pool includes Familiar.

CSV fields are panel, global pair number, display order, request within display, predicted slot, eight grades, and the eight corresponding flags. Count each request once. The questions, labels, answer strings and images are absent. For the exact input layout see [the schema](SCHEMA.md#matched-site-choices).

## Rebuild the sets and intervals

Form gains where 000 fails and 111 succeeds. Shared errors are requests where both fail. Fixed is the sum of successes on these two sets. Lost counts failures on the remaining requests, where 000 succeeds. Thus hits equal the original 000 hits plus Fixed minus Lost. In the detailed output each contrast has the signed count, the extreme totals under reassignment, and multiplicities for individual contributions −2 through +2 among eligible requests. A single difference cannot attain the endpoints ±2.

On each of gains, shared errors, all 000 errors and all requests compute four contrasts. Subtract 001 from 101, subtract Keep from X, subtract the first difference from the second, and subtract 101 from X. All terms use the same new batch. The third contrast compares the same change of suffix sums under two allocations. From 001 to Keep the per-key multipliers change from (7/4, 1/4) to (2, 0). From 101 to X they change from (1, 1) to (8/7, 0). Both changes block the partner and increase favored weights relative to text keys. The comparison cannot isolate either part of this change. See also the [all-sites comparison](HARD_ALLOCATION.md). The last contrast was added before running the new model, giving a single family of sixteen.

Sum each contrast within complete pairs. Independently within Single, Two cues and U, draw 157, 226 and 174 pairs with replacement. The analysis uses exact integer counts. Each pair has equal probability within its panel, zero contrasts included. Give each total the smallest symmetric integer radius covering at least 319/320 of these draws around the original total. The sixteen intervals jointly cover at least 95 percent of this fixed empirical resampling law by a union bound. They do not account for prior model, question or setting selection. The exact law and the observed variance agree on the first two moments.

For a separate sensitivity calculation allow each grade with a top tie on an active step or a length stop to change independently within and across requests. Reuse a grade wherever that call appears. Rebuild eligibility for each assignment. Enumerate the contrasts within each request and sum the minima or maxima. A strict sign must agree under the interval and the reassignment range. Additional contrasts have descriptive counts and flag ranges only.

## Cross-run checks

The 18-row block includes both possible prediction directions. Compare twelve physical rows per request to the prior menu, and separately twelve to the earlier eight readings. The latter check maps 100 to its previous coordinates. Check all previews, masks, token sequences, decoded texts, flags and grades before interpreting agreement. Any observed discrepancy must be retained. The main comparisons always use the new block.

The separate `hindsight` object compares X with Any, the per-request maximum over eleven equal-site readings from the earlier run. It requires matching common exported fields and a complete, clean menu comparison in `data/matched_s/links.json`. Without that evidence this object is empty and `hindsight_status` gives the reason. Under this convention, identical repeated baseline answers share one grade wherever reused, including when defining a gain. This conditions on agreement between executions. Any requires the answer key. It does not include X, Z, 101 or 111.

## Recreate model calls

Use the data and pinned environment in [the rerun guide](RERUN.md). Keep the scoring references and previous outputs separate from the clean work directory. Prepare the same public photo inputs as for the eleven choices.

~~~sh
python -m rerun.inputs list photos 7b
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs mseval7
python -m rerun.jobs mssm7 --run
python -m rerun.check_matched_s_tokens --work work mssm7
python -m rerun.matched_s mssm7 --work work
~~~

Review both batch orders, independent split replay, token verification and memory use on the ungraded pair. Joining prefix and suffix into one model call can change first tokens. Use the split calculation in the formal run. The original external time limits for the two workers were 600 and 7,200 seconds.

~~~sh
python -m rerun.jobs mseval7 --run
python -m rerun.check_matched_s_tokens --work work mseval7
python -m rerun.matched_s mseval7 --work work --require-identical
~~~

For a separate export replace the last flag with `--save scores/matched_s/mseval7.json.gz`. To compare executions, place the preceding scored work outputs for the [menu](SUFFIX_MENU.md), [Familiar and Single](EIGHT_CHOICES.md), [Two cues](FACTOR.md) and [U](HINT.md) under `earlier` with their matching manifests. Keep full logs private.

~~~sh
python -m rerun.matched_s_link work earlier
~~~

Compare both returned sets of counts with `data/matched_s/links.json`. If reproducing from other measurements keep the new linkage checks beside those measured records. The archived inputs remain separate.
