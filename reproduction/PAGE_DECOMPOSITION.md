# Masking and boosting on a stored two-page prefix

[The page sweep](PAGE_SUFFIX.md) holds the sum of nominal visual weights at 384. That design cannot test a mask on its own. [The photo experiment](ORDINARY_SUFFIX.md) motivates relaxing this constraint on the same two-page inputs. We compare each operation against the corrections made by changing the stored sites.

## Recompute the reported comparisons

Use the numerical environment in [the setup instructions](RERUN.md). Run the following in the reproduction directory. This route needs NumPy and the included anonymous grades. It does not load a model or any document images.

~~~sh
python -B -m analysis.decomposed_page
python -B -m unittest discover -s tests -p test_decomposed_page.py
~~~

The frozen 3B preview chooses the page with the greater mean log likelihood for the question. The selector never reads evidence labels or answers. Both full pages enter the 7B vision encoder. The controls store 336 sites from the prediction and 48 from its partner. The unit-weight prefix ends immediately before the question. From the first question token through generation, add the logarithm of each multiplier to attention logits for that page's visual keys. Mask keys at zero and leave all text terms unchanged. A suffix mask cannot erase information that has already entered another state.

| Rule | Predicted | Partner | Nominal visual total | Column if first | Column if second |
|---|---:|---:|---:|---:|---:|
| O | 1 | 1 | 384 | 8 | 0 |
| O check | 1 | 1 | 384 | 17 | 9 |
| D, mask | 1 | 0 | 336 | 13 | 4 |
| U, boost | 8/7 | 1 | 432 | 7 | 2 |
| Z, both | 8/7 | 0 | 384 | 5 | 3 |
| Hard, rebuild | 1 | absent | 384 | 16 | 10 |

Hard stores all 384 sites from the predicted page. It is outside every menu. The remaining six columns repeat settings 96, 360 and 372 at the positions in [grid A](PAGE_SUFFIX.md). Clone rows and columns representing the reverse choice provide checks and receive no extra votes. The nominal total counts weighted keys before including text and the query-dependent logits. It does not give the probability assigned to either page.

The archive includes `data/decomposed_page/dceval7.json.gz` with 834 rows, each with 18 columns for ANLS, exact match, length, cap, first-step tie and any active tie. Its identifiers use the same conventions as [the earlier sweep](PAGE_SUFFIX.md). `links.json` records the comparisons to A, B and the earlier Hard run. The 831 distinct inputs produce 14,958 physical replies and 15,012 reference grades per scoring rule. The new grid supplies every entry in the five measured rows above. The checks compare 14 common columns to A, 10 to B and eight to the earlier Hard run. Historical scores never replace a discrepancy.

## Read the output

Read `panels.all` for the main comparison. Each of 173 components gets equal weight divided among its records. Keep the 126 cases of disagreement between preview and annotation. The other panels use exact matching, agreement only or inputs without repetitions, following [the same definitions](PAGE_SUFFIX.md). Values such as `"3/7"` are reduced fractions. Scores and differences are on a 100-point scale. Shares are unit fractions.

For grades o, h and x on a reference, gain is the positive part of x minus o. Loss reverses those arguments. G averages the gains of Hard. J averages the smaller of the candidate gain and the Hard gain on each reference. Divide J by G after averaging. `steps` also reports movements along both paths from O to Z. `D_Z` counts grade agreements, disagreements and active top ties or 32-token caps. A tie at a later step counts as late only when the first step was clear.

A11 gives each record its highest grade among O, Z, 96, 360 and 372 from this grid, 192 and 288 from A, and 0, 12, 24 and 48 from B. Verify its equality with the previous eleven-way maximum on every record. A12 also permits D. A13 adds U to A12. These upper bounds can use answers and choose separately on repeated records. Read `needed` for the additional J required to reach half from A11. Exceed it for a majority. `extra_D` and `extra_DU` give the two cumulative additions. `extra_U_given_D` gives the second increment in this order only.

The six tests of 2J − G and two paired differences in J share 120,000 draws of 173 components with replacement under NumPy PCG64 seed 26122055. Use rank 119,251 of the absolute centered deviations, counting from one. This is a nominal family of eight at 5% by Bonferroni, conditional on the empirical resampling law and subject to simulation error. Separately, allow any score in [0,1] for each active tie or cap and use it consistently within each reference. Optimize a difference by taking opposite extremes for its two candidates. For an envelope omit the O copy when computing J. In both cases evaluate the remaining piecewise linear expressions at endpoints, fixed grades and equality boundaries for free O and Hard scores. These ranges can be conservative across repetitions. A sign requires both intervals strictly on the same side of zero. An unresolved sign leaves the comparison open. The inputs have been studied before.

## Collect new model outputs

Only this route needs the original model, indexed data and compatible hardware. Complete the [two page grids](PAGE_SUFFIX.md) including the preceding native and Hard readings in one clean work directory. Keep their raw folders and the exported files in `work/comparison`. These two additional jobs have their own launcher. Omitting `--run` prints the command. Check that the GPU is idle before each launch. Allow at least 3 GiB of free disk beyond all inputs. Worker output goes to the corresponding log in the work directory. Use the reproduction directory as the starting point for every block.

~~~sh
set -e
python -B -m rerun.page_decomposition_jobs dcsm7 --work work --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -B ../rerun/check_decomposed_page_mass.py)
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_decomposed_page_tokens.py dcsm7)
python -B -m rerun.decomposed_page_check dcsm7 --work work
~~~

The original calibration checks 36 non-stress replies on two prompts, reverses the batch order and forces 32 steps on a separate pass. Require all checks, minimum first-logit cosine above 0.99, at least one tenth of memory free at measured checkpoints, less than nine tenths reserved, and sufficient resources for the full run. The time limits are 900 and 6,300 worker seconds with two seconds of margin in the launcher. The evaluation launcher repeats the CPU mass and development token checks, reads `setup` in seconds from `work/dcsm7.log` and obtains `prepared` and `stress_time` from the first gallery in `work/dcsm7/0000.json`. It requires the ceiling of 180 + 1.25 × (setup + 184 × prepared + 831 × stress_time) to be at most 6,300 seconds. The original development projected 3,394 seconds. The disk reserve before the full run is the larger of 3 GiB or 1 GiB plus 4,986 times the total bytes of the development log and the files under `work/dcsm7/`. Use the evaluation check and link step below before interpreting any result.

~~~sh
set -e
python -B -m rerun.page_decomposition_jobs dceval7 --work work --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_decomposed_page_tokens.py dceval7)
python -B -m rerun.decomposed_page_check dceval7 --work work --save work/comparison/decomposed_page/dceval7.json.gz
python -B -m rerun.decomposed_page_link --work work
python -B -c 'from pathlib import Path; import json; from analysis.decomposed_page import analyze; print(json.dumps(analyze(Path("work/comparison")), indent=2, sort_keys=True))'
~~~

The link step regenerates four exports from the supplied raw records in separate processes before comparing shared answers, first-step logit hashes, flags and grades. A mismatch with A or B stops the enlarged analysis. Check any difference from the original Hard run separately. To require exact equality of the newly parsed grade records with the included export, also pass `--require-identical` to the evaluation grade check. This option alone does not compare raw token traces. This check runs before writing a new export. Keep comparison grades outside the data directory.
