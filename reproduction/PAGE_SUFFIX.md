# Reweighting O's stored two-page prefix

The 7B reader keeps 384 visual sites from two pages. O stores 336 on the page favored by a frozen 3B preview and 48 on its partner. Hard moves all 384 to the prediction. Both encode both pages. We ask how much of the **positive** change from O to Hard can be reproduced on O's original keys by setting one image-level coefficient per page from the question through generation. All 126 wrong preview choices remain. Public page annotations and answer keys play no part in the choice.

## Recompute from the included grades

Run in the reproduction directory with NumPy installed as in [the environment guide](RERUN.md). No model or images are required.

~~~sh
python -B -m analysis.page_suffix
python -B -m unittest discover -s tests -p test_page_suffix.py
~~~

Read `panels.all.rows` for the principal results. For each setting the program prints reduced fractions, preserving ties even when a decimal approximation would not. For an entry like `"3/7"`, use `float(Fraction("3/7"))` after importing `Fraction` from `fractions`. All levels, changes and radii are on a 100-point scale. The ratio `share` is on a unit scale and exists only when the denominator is positive.

The same 834 reference records cover 831 distinct inputs in 173 components. Give each component equal weight, then divide its weight equally among its records. For grades o, h and x on one reference calculate these contributions before averaging.

| Key | Calculation |
|---|---|
| G | Positive part of h − o |
| hard_loss | Positive part of o − h |
| gain, loss | Positive parts of x − o and o − x |
| J | Smaller of gain and G |
| C | 2J − G |

The share is the **ratio of sums** J/G. The fixed choice `best` maximizes J after aggregation. The Any row sets x to the largest grade among the eleven candidates on each reference, including O and excluding Hard. It can use answers and can disagree between two references to a single input. It bounds any selector on these eleven settings. A larger share need not improve total ANLS. The [original allocation experiment](HARD_ALLOCATION.md) measures Z with its own comparison family.

## Which rows are linked?

Both grids use the worker's original indexing from zero, after restoring orientation. A suffix assignment s multiplies attention terms on the predicted page by s/336 and the partner by (384 − s)/48. The two unit multipliers give O. Zero suppresses the affected keys in the suffix, leaving the prefix and text coefficients intact. Hard is a different prefix with unit coefficients. There are four distinct prefixes per grid.

| Grid A | Grid B | Prediction first | Prediction second |
|---|---|---:|---:|
| Hard | Hard | 16 | 10 |
| 336 (O) | 336 (O) | 8 | 0 |
| O duplicate | O duplicate | 17 | 9 |
| 384 (Z) | 384 (Z) | 5 | 3 |
| 96 | 96 | 6 | 1 |
| 192 | 0 | 7 | 2 |
| 288 | 12 | 13 | 4 |
| 360 | 24 | 14 | 11 |
| 372 | 48 | 15 | 12 |

There are 29,916 generated replies, 9,972 selected input and policy combinations and 10,008 reference grades per rule. Use A for shared settings. Take only 0, 12, 24 and 48 from B. A and B must agree on their ten shared physical rows for every input before joint analysis. The included grades allow checks of the six numerical fields. A full replication additionally checks the raw records, including answer tokens, stopping, logits and gaps. Older results provide a separate comparison. They never replace a current measurement.

## How much can we conclude?

The menu and decision rule were fixed before the two new measurements on previously studied inputs. Resample 173 components together with replacement. Use 120,000 draws under PCG64 seed 26122054. For each fixed setting and Any, rank the absolute deviations of C from its measured value. Use the 119,501st value from smallest, including ties. Fields `below` and `through` bracket this rank. This implements a nominal Bonferroni family of twelve at 5%. Rank comparisons are exact for the realized draws. Monte Carlo error remains.

Separately let a grade with an active tie or a cap range over [0,1]. Reuse each occurrence of the same grade within a reference. When s = 336, x and o coincide. For Any the baseline can be omitted from the maximum in J. Evaluate the endpoints for every free alternative by monotonicity. Optimize the remaining piecewise affine expression over o and h at fixed grades, ties and endpoints. The result can be an outer range across repeated references. A fixed setting supports a majority only with two strictly positive lower endpoints for C. Excluding a majority throughout the grid requires two strictly negative upper endpoints on every fixed setting. The sign for Any is reported separately. These statements do not quantify uncertainty for a selected share or for other weight families.

Three additional summaries are descriptive. `exact` uses one vote per record and compares the prediction to every reference after lowercasing and trimming whitespace. As in Section H.1 and `rerun/programs/mp_design.py`, an empty prediction or the reserved string `none` after this normalization always scores zero under both exact matching and ANLS, even if it matches a reference. `agreement` keeps the 708 records where the prediction agrees with the annotated page and renormalizes their original weights. `unique` drops all six records attached to repeated inputs and rebuilds weights from the remaining 828 records.

## Collect the measurements again

Only this part requires the original data and hardware. First follow the document jobs in [the Hard study](HARD_ALLOCATION.md) through the verified 7B export. Retain `mppsm7`, `mppeval3`, `mppeval7`, `hpeval7`, the indexed inputs and the snapshot cache in the same work directory. Use a fresh work directory for a new collection. The replication is conditional on the archived preview decisions and native layout. A different set of decisions stops the check.

The following uses a POSIX shell with assertions enabled. Run each command from the reproduction directory. Omitting `--run` prints the worker command. The launcher selects the grid, verifies dependencies and refuses an existing destination. The operator should confirm an idle GPU, sufficient memory and at least 3 GiB spare disk in addition to the indexed data before each launch. The original study allowed at most 10,800 worker seconds including development. The per-job timeouts have a two-second margin. The optional small CPU structural test is not an inference benchmark.

~~~sh
set -e
for run in qasm7 qbsm7
do
  python -B -m rerun.page_suffix_jobs "$run" --work work --run
  (cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_quota_page_tokens.py "$run")
  grid=$(printf '%s' "$run" | cut -c2)
  PAGE_MENU_GRID="$grid" python -B -m rerun.quota_page_check "$run" --work work
done
~~~

Check both calibrations before the two full jobs. The 36 one-pass comparisons per grid use the original and longer prompts. The separately forced 32-step pass only measures cost. The original admission rule used a minimum cosine strictly above 0.99, recorded token changes, at least a tenth of memory free at measured checkpoints, less than nine tenths reserved and a joint projection within the allowance.

~~~sh
python -B -m rerun.page_suffix_jobs qaeval7 --work work --run
python -B -m rerun.page_suffix_jobs qbeval7 --work work --run
~~~

Open neither evaluation until both have ended successfully. Then verify decoding and numerical reconstruction in separate interpreters per grid. The Hard guide also prepares the preview, native and earlier measurement files for `work/comparison`.

~~~sh
for run in qaeval7 qbeval7
do
  (cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_quota_page_tokens.py "$run")
  grid=$(printf '%s' "$run" | cut -c2)
  PAGE_MENU_GRID="$grid" python -B -m rerun.quota_page_check "$run" --work work --save "work/comparison/quota_page/$run.json.gz"
done
python -B -m rerun.quota_page_link --work work
python -B -m analysis.page_suffix --data work/comparison
~~~

The link command independently regenerates the three grade packets from raw measurements before comparing them with the specified exports. A mismatch between current grids precludes a joint result. Differences against the earlier Hard experiment are reported separately. The last command reads only `work/comparison`. It requires `preview.json.gz`, `grids/mppeval7.json.gz`, `hard_page/hpeval7.json.gz` and the two `quota_page` exports. Add `--require-identical` to the CPU grade check for each evaluation to require exact equality to the corresponding **parsed** archived record, before saving. This option does not compare compressed bytes or establish equality of raw token traces.
