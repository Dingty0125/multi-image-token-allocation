# Which replacement preserves the corrections we value?

A candidate can answer more questions correctly while losing many of an allocator's successful corrections. Compare eight readings on exactly the same requests. Decide whether all successes earn the same credit or whether retaining a correction from a reference system earns extra credit. These eight paired readings exclude routing to one photo, using other splits and changing the preview or reader. A separate direct single-photo run on Familiar beats the ordinary 7:1 allocation. No head-to-head with 101 or serving speed follows from that comparison. This calculator describes recorded answers. It does not select between methods at prediction time.

## Try it offline

Run from the reproduction directory with Python 3.11 or 3.12. These commands only use the standard library and the anonymous records.

```sh
python -BS choose_reading.py --table --value 3
python -BS choose_reading.py
python -BS choose_reading.py --value 3
python -BS choose_reading.py --panel completed --value 3
python -BS choose_reading.py --panel previous --value 199/33
```

In the last example the two panels with previously known eight-setting outcomes have 2,504 requests and 304 ordinary corrections. Reading 101 answers 1,926 requests correctly and retains 271 corrections. Reading 111 answers 1,760 correctly and retains 304. Their difference at value a is 166 − 33(a−1). At 199/33 they tie at the top. With arbitrary regrading of tied or capped calls, 101 is guaranteed a top place through 61/18 and 111 from 79/7. The intervening gap means that no single reading is a winner under every permitted assignment.

Use `--table` for a compact ranking at the chosen value and the exact intervals over which each method is optimal. The default JSON output lists correct answers, retained corrections, additions, missed corrections, other losses and the weighted score. `highest` includes every tied leader. The intervals are closed at finite endpoints. A final `null` means there is no upper bound. `under_all_regradings` and `marked_intervals` report the leaders that remain optimal whatever grades the marked calls take. All counts have one unit per request even when groups differ in size.

## Change the input

Choose a new file for the following export. Use the [full grid schema](FACTOR.md) for other paired grades. The column names are `group,request,width,000,001,010,011,100,101,110,111`. Use one fixed positive integer width, nonempty group and request IDs, one row per distinct request ID and decimal grades from zero through one. Every grade must refer to the same request, order, prediction and grading rule. The calculator checks IDs and grades. Confirm the input alignment from the model logs.

```sh
python -BS choose_reading.py --export > full-photo.csv
python -BS choose_reading.py --csv full-photo.csv --value 3
```

A grade-only CSV omits marks, so it reproduces the fixed scores and their envelope. The calculator integrates fractional grades over common pass thresholds. Let b and o be 000 and 111, and x the candidate. The amount of correction is max(o−b,0) and the part retained is max(min(o,x)−b,0). Misses are the difference. The other losses equal max(min(o,b)−x,0). Additions equal max(x−o,0). Thus x is o plus additions less both losses. Sum x plus (a−1) times retained credit for any rational a at least one. Intersect the resulting linear inequalities against every other candidate to find its optimal interval. At a = 2 a success on a binary gain earns one additional unit.

## Understand the eight settings

A bit pattern gives the retained count split, nominal prefix sums and nominal suffix sums in that order. Zero assigns equal shares. One gives the predicted image seven eighths. The 7B preview uses 48 sites on each image and picks the larger presence score or the smaller absence score, breaking ties in favor of the first displayed image. All settings keep 288 out of 768 sites, with counts of 144 and 144 or 252 and 36. In each phase and each layer multiply a visible visual key's unnormalized weight by that image's nominal sum divided by its final count. Preserve order, geometry and the causal mask. Sums refer to visible coefficients when all visual keys are available. They do not determine actual attention probabilities.

At 101, keep 111's sites. In the prefix multiply contributions from the predicted image by 4/7 and the other image by four. Leave nonvisual keys alone. Restore unit multipliers from the first user-text token through generation. Reading 101 has the same mathematical prefix as 100 and the same suffix **rule** as 111. The prefix hidden states need to be recomputed relative to 111. A shared rule does not imply identical suffix logits, so all scores come from measured calls.

| Grid | Pairs | Requests | Input file |
| --- | ---: | ---: | --- |
| Familiar | 136 | 1,088 | `complete/fppair7` groups 0–135 |
| Single | 157 | 628 | `complete/fppair7` groups 136–292 |
| Two cues | 226 | 1,808 | `factor/fxtext7` |
| U | 174 | 696 | `hint/hteval7`, word 0 only |

Paths are relative to `data/` with extension `.json.gz`. These four samples have no overlapping photos. `completed` combines the first two, `previous` the last two, `all` the four. Also available separately as `familiar`, `single`, `two` and `U`. U uses the original wording. The field with the word “unknown” defines a different set of gains. Human annotations help construct the questions and pairs. Neither the reference slot nor the designated answer decides the predicted slot. Retain prediction mistakes.

## Recompute the tables

```sh
python -BS -m analysis.eight_choices
python -BS -m analysis.eight_anchors
python -BS -m unittest discover -s tests -p 'test_eight*.py'
python -BS -m unittest discover -s tests -p test_choose_reading.py
```

The [earlier paired grids](PHOTO_MATCH.md) already contain six of the settings for Familiar and Single. We obtained 010 and 101 in a new batch that measures all eight. The original images, prompts and directions are familiar. The other two panels had complete readings before these comparisons were specified. Only use internally complete batches, one order per estimate. Keep the earlier [four-panel calculation](PHOTO_POOL.md) attached to its original grids.

For the first two panels together, six prespecified counts compare 101 to 111, 100 and 001 overall, to 100 and 001 on ordinary gains and to 111 at value three. The first analysis gives scores, differences and per-term ranges as recorded, low and high. A mark is any top tie at an active step or failure to stop by decision 24. A stop on that decision is allowed. Give each marked call either grade, share every repeated physical grade in an expression and recompute gain membership. The gap between two binary scores is d in {−1,0,1}. If g is the gain indicator recomputed in the same assignment, the smallest pair (d,dg) in lexicographic order minimizes d + (a−1)dg for all a ≥ 1. Different d have strictly ordered signs and equal d are ordered by the second coordinate. Sum the minimizing lines over requests. Intersect the half-lines for all opponents. This proves weak optimality under every regrading on exactly the interval returned for a candidate. A different counterexample may exclude a candidate against each opponent.

Resample complete pairs with replacement independently within each panel at its original size. The [exact law](PHOTO_POOL.md) uses integer counts throughout. Each radius is the smallest integer containing at least 119/120 of the mass around the corresponding observed count. By a union bound, at least 95% of empirical resamples satisfy all six marginal radii at once. No independence among statistics is required. This calculation uses recorded grades. The regrading calculation uses the fixed sample. No joint robustness to both operations is implied. Neither check accounts for selection of the panels or comparisons.

## Change the reference only

The secondary analysis keeps the two candidates fixed and changes which answers qualify as corrections. It was specified during the new run, before reading its outputs. Use M minus C. For QP compare 001 with 100 on ordinary gains from 000 to 111, then on gains from 000 to 101. For PQ compare 011 with 110 and change the gain endpoints to 010 and 111. In `split`, each triple gives the number of gains and exclusive M and C successes. Add retained to departing counts for the ordinary net, or to entering counts for the matched net. The difference is the contribution of arrivals less departures. For the matched net alone, use the [lookup screen](ANCHOR_SCREEN.md) on records where the two candidates disagree. At QP read 101 only after a 000 failure. At PQ read 010 only after a 111 success. This shortcut does not also give the denominator of corrected requests.

The three signed sums under each of two choices of controls define a separate family of six. Check their original signs, new signs and movements with the same two criteria as above. A positive sign requires the observed count to exceed the radius and the marked minimum to be positive. Reverse both inequalities for a negative sign. A reversal needs both signs in opposite directions. A movement can clear zero when one level does not. Familiar plus Single was the designated subset. Other combinations are descriptive. The 95% requirement applies within a family and subset only.

## Regenerate from source assets

Use a new working directory with the [GPU environment and pinned inputs](RERUN.md). Run from the reproduction directory. Prepare the photographic assets and 7B checkpoint at the listed paths. The shared origin configuration contains digests, no prior answers. The jobs check that the original device and software revisions match. Preparation reads annotated indices and derives prompts and references in memory. Only the answer-free manifest goes to the worker. The scorer writes the reference file after completion. Keep the main run separate from preparation and scoring. For an independent replay, check the time and memory limits during execution and save and review the two tokenizer reports before accepting grades. The launcher does not automatically enforce these time or tokenizer checks. Keep the indices, traces and generated texts private.

```sh
python -m rerun.inputs list photos 7b
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs fppair7
python -m rerun.jobs fpsm7 --run
python -m rerun.check_fill8_tokens --work work fpsm7
python -m rerun.fill8 fpsm7 --work work
```

The ungraded development pair includes a longer test prompt and 180 one-pass comparisons. Check both orders, the replay report and memory availability before the full run. The recorded limits were 600 seconds and 7,200 seconds on the two workers, with reserved memory below 90% at the checks. Monitor the repeated checks and time when launching new work.

```sh
python -m rerun.jobs fppair7 --run
python -m rerun.check_fill8_tokens --work work fppair7
python -m rerun.fill8 fppair7 --work work --require-identical
```

Use `--save scores/complete/fppair7.json.gz` instead of the comparison flag for a fresh grade tree. Put the corresponding [Two cues](FACTOR.md) and [U](HINT.md) grades under `scores/factor/` and `scores/hint/` before calling each analysis's `analyze(Path("scores"))` from Python. Verify the original display order and any deviations across the two layouts before interpreting fresh results. Preserve the included files.

To compare executions, run the [original paired photo procedure](PHOTO_MATCH.md#regenerate-from-source-assets) separately. For a complete work tree called `work` and the original paired tree called `paired`, run the following after scoring both.

```sh
python -m rerun.fill8_link work paired
```

See the [record layout](SCHEMA.md#completing-the-same-grid-on-familiar-and-single) for interpretation. Compare the result to `data/complete/links.json`. Four physical positions, at zero-based indices 2, 6, 11 and 15, have different meanings across these executions. Fourteen are comparable. Layout checks within a grid and batch changes between grids are different comparisons. No inference about execution speed follows from the number of extra grades read by the analysis.
