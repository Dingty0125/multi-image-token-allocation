# Which part of a reallocation helps?

At a fixed total, change one of three settings. In bit order the settings are retained counts (K), nominal image weights in the prefix (J), and nominal image weights from the first question token onward (S). In these tools K names the **split** of the fixed width. The paper also uses a scalar K for the width itself. Each 0 gives the two images equal shares. A 1 assigns seven eighths to the preview choice. The equations only need two consistently defined settings per factor. Keep both images, question, direction, ranking and positions fixed. Restore retained sites to their original order. At every query, assign each visible visual key its image's nominal sum divided by its final retained count. Preserve every causal exclusion and leave nonvisual keys neutral.

For a given request, 000 is the balanced reading and 111 changes all three settings. The [six-read comparison](ANCHOR_SCREEN.md) supplies 000, 111, 011, 100, 001 and 110. The separate text-matched study measures 010 and 101 as well. Neither reading on an old photo can be inferred from the new photos.

## A small offline example

These commands use only the Python standard library. Start from the reproduction directory. Keep the two batch layouts separate. Each exported request ID includes its layout to detect accidental cross-pairing. Add `--exchange` to **each** export and filled-packet command for the second layout and use separate files.

```sh
mkdir factor-example
python -BS factor_choices.py
python -BS factor_example.py --export P > factor-example/P.csv
python -BS factor_example.py --export Q > factor-example/Q.csv
python -BS factor_example.py --export full > factor-example/full.csv
python -BS switch_effects.py --paired factor-example/P.csv factor-example/Q.csv --exact
python -BS switch_effects.py --full factor-example/full.csv --exact
python -BS factor_example.py --filled fixed > factor-example/fixed.json
python -BS anchor_screen.py --mode fixed factor-example/P.csv factor-example/Q.csv --filled factor-example/fixed.json --exact
python -BS factor_example.py --filled reverse > factor-example/reverse.json
python -BS anchor_screen.py --mode reverse factor-example/P.csv factor-example/Q.csv --filled factor-example/reverse.json --exact
```

The selection check extracts 904 ordered pairs of Yes-minus-No scores and sends the scores alone to a separate process. For each cue and display its two outputs are the choices for presence and absence. The parent compares those choices to every selected slot before counting errors against annotations. Use `--choices-only` to inspect the choices. This replay checks the rule on recorded scores. Regenerating the scores from the photos takes the model.

To evaluate a different reader, supply a full UTF-8 CSV with header `group,request,width,000,001,010,011,100,101,110,111` or use the two [aligned four-reading CSVs](ANCHOR_SCREEN.md). A spreadsheet can strip leading zeroes from headers. Keep them as text. Use one positive integer width, trimmed nonempty text identifiers, unique request IDs and a decimal grade in [0,1] in each cell. The larger grade must be better. All records enter the denominator. A group has equal weight with every other group and divides it equally among its own requests. All outputs are in points over the full population. Use `--exact` for rational results. Columns may be reordered, and the two files need identical groups, requests, widths and anchor grades. Check that the interventions and selected direction really match. Equality of numbers alone cannot verify that design.

## How to read a comparison

For S versus K the following quantities compare suffix weights with retained counts. The controlled readings can make errors that the two anchors do not make.

| Output | Signed grade difference |
| --- | --- |
| `alone` | 001 minus 100, changing only S or only K from 000 |
| `removal` | 011 minus 110, the loss on removing S minus the loss on removing K from 111 |
| `uniform` | Mean of the two differences, equivalent to the difference in average contributions across the six orders |
| `low`, `high` | Smaller and larger of the two endpoints |
| `strict` | Higher factor under every common nonnegative symmetric context weighting, or null |

The two endpoints compare S with K at balanced and skewed prefix sums respectively. Giving each subset weight according to its size makes the contrast a convex combination of the endpoints. The same weights must apply across factors, requests and thresholds. These are descriptive extrema across weighting choices. There is no resampling or uncertainty bound in this command. The uniform contributions are [Shapley values](https://doi.org/10.1515/9781400881970-018). Arbitrary common size weights need not allocate the entire score change. For the underlying semivalue difference see [Wang and Jia, page 4](https://proceedings.mlr.press/v206/wang23e/wang23e.pdf). The full grid adds the other two comparisons and each separate uniform contribution.

`overall` uses all scores. `corrections` uses only thresholds at which 000 fails and 111 passes. If their grades are b and o, a reading scoring x receives max(0, min(x,o) − b) in that calculation. Consequently `eligible` is the ordinary gain in points. Do not multiply a raw grade difference by the length of the gain interval. A value of zero for `eligible` makes per-gain ratios undefined. The [fixed and reverse screens](ANCHOR_SCREEN.md) change eligibility and answer different questions. Their commands replay only the lookups that could affect the signed sums. All model readings were made densely.

## Keep the controls fixed and change the anchors

Use the full CSV above. This decomposition needs both new readings. On the original photo or document panels these entries are missing.

```sh
python -BS gain_exchange.py factor-example/full.csv --exact
```

The two control pairs are unchanged within each comparison. QP compares 001 against 100. Ordinary corrections use 000 to 111. Replace 111 with 101 to match balanced nominal prefix sums on all four arms. PQ compares 011 against 110. Replace 000 with 010 to match skewed sums on all arms. For each comparison, retain the intersection between the two gain intervals, lose the original part outside it and add the new part outside it. The output reports gain, M only, C only and their signed difference in unweighted threshold mass and equally weighted group means in points. Each exclusive success is integrated over the gain interval. Partial credit can place one record in two rows.

| Pair | Change of membership | Gain mass | M only | C only | Net |
| --- | --- | ---: | ---: | ---: | ---: |
| QP | Kept | 202 | 24 | 41 | −17 |
| QP | Lost | 24 | 3 | 8 | −5 |
| QP | Added | 136 | 83 | 4 | +79 |
| PQ | Kept | 217 | 56 | 45 | +11 |
| PQ | Lost | 9 | 4 | 3 | +1 |
| PQ | Added | 333 | 173 | 9 | +164 |

On this binary panel the mass is an integer count. Add Kept and Lost for the ordinary result. Add Kept and Added for the result with the prefix fixed. For QP this changes −22 to +62. The net on Kept stays at −17 throughout. In these data the same eight requests occur in every group, so multiply counts by 100/1,808 to get points. This is a descriptive check of eligibility, outside the simultaneous comparison of the three isolated changes. It requires full measurements to explain the complete membership shift. The next section addresses a different task, finding just the signed totals.

## Requesting only the needed grades

Start with the two known CSVs above. Each contains the same anchors, giving six distinct readings. The extra grades are 010 and 101. For one selected direction these share their count and prefix settings with 011 and 100 respectively. They can use separate forks from the same four mathematical prefixes as the six readings if the model state and positions match exactly. Both new readings apply unit multipliers from the question onward.

| Target after six readings | Required extra grades |
| --- | --- |
| Three single changes on ordinary gains | 010 on each record with o > b |
| Three removal losses on ordinary gains | 101 on those same records |
| Uniform-order contributions and pair differences on ordinary gains | Both on those records |
| Two signed contrasts fixing the prefix in all four readings | [The fixed screen](ANCHOR_SCREEN.md) |
| Both sets of contrasts, with all single and removal totals | Union of the last two sets |

The plan is exact under a product set of unknown grades with both 0 and 1 allowed for every unknown. Hold all known grades, record weights and choices fixed. An unqueried grade can change credit on an ordinary gain by o − b when it varies from 0 to 1. It has no such effect when o ≤ b. In particular, the difference in average contribution between suffix and prefix has coefficient +1/2 on the clipped 101 grade and −1/2 on the clipped 010 grade. Each missing grade in the union can therefore affect at least one requested output even after all other grades are known. For the corresponding **all-request** average contributions every record requires both grades.

The following commands run entirely offline. The first writes the plan. Each query pairs a request ID with a bit string. Its `grade` starts as null. With another model, fill exactly those entries with finite decimal grades from 0 to 1, leaving metadata unchanged. Use the filled file with `--filled` in place of `--replay`. The second command reads the full exported grid, checks all six known readings and supplies exactly the planned grades to the calculator. Both commands accept `--task` with `singles`, `removals`, `marginals` or `combined` (the default). For the fixed contrasts alone use `anchor_screen.py`.

```sh
python -BS extra_readings.py factor-example/P.csv factor-example/Q.csv > factor-example/plan.json
python -BS extra_readings.py factor-example/P.csv factor-example/Q.csv --replay factor-example/full.csv --exact
python -B -m analysis.factor_cost
```

The last command reproduces the lookup counts on the two earlier paired photos, two ANLS document panels and text-matched photos. Within those executions only the last panel has the two extra grades. A [separate completion](EIGHT_CHOICES.md) measures the original photo prompts under all eight settings. On those pairs both layouts are checked separately. The output `grade_requests` counts pairs of record and reading. `gain`, `singles`, `removals`, `fixed_points` and the fields in `corrections` are in points over all groups. `fixed_points` uses the balanced and skewed gain definitions separately. `corrections` uses the ordinary gain throughout.

Use these counts for the numerical targets specified. Common generations, model constraints, costs of recovering a cache, flag analyses and the much easier question of a sign alone can change the required work. A dense replay checks the algebra without measuring a faster execution.

## Full analysis from anonymized scores

Use the [CPU environment](README.md) with NumPy. The first program recomputes the primary simultaneous comparisons, adverse regradings, correction patterns, per-layout decisions, and sparse and dense checks. The second independently integrates thresholds for the supplemental marginal comparisons. Use `--panel text` on the second command to restrict it to the new panel.

```sh
python -B -m analysis.factor
python -B -m analysis.factor_contrasts
python -B -m unittest discover -s tests -p 'test_switch_effects.py'
python -B -m unittest discover -s tests -p 'test_extra_readings.py'
```

## Regenerate from source assets

Use a **fresh** work directory and the GPU environment in [RERUN.md](RERUN.md). This exact reconstruction checks the device, the versions and original code identities against `rerun/factor_origin.json`. That file contains configuration and digests only. Staging it under `work/pheval7` does not create a completed job or supply any old prediction. Use the specified RTX 3090 environment for literal replication. Keep assertions on. The following commands require the pinned photographic data and 7B checkpoint. The inventory command lists the paths. Supply the files according to the provider terms or use the optional fetcher in the general guide.

```sh
python -m rerun.inputs list photos 7b
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.factor_inventory --work work
python -m rerun.jobs fxtext7
python -m rerun.jobs fxsm7 --run
python -m rerun.check_factor_tokens --work work fxsm7
python -m rerun.factor fxsm7 --work work
```

The first development pair is ungraded. Check its two layouts, 180 replay comparisons and resource use before continuing. Failed outputs are ineligible. The job runner checks prerequisites and completed outputs. The operator controls device availability, time and storage. The raw files may contain generated text and local references. Keep them private.

```sh
python -m rerun.jobs fxtext7 --run
python -m rerun.check_factor_tokens --work work fxtext7
python -m rerun.factor fxtext7 --work work --require-identical
```

The worker reads a prompt manifest without designated answers or direction labels. Annotations do enter pair selection and question construction. The scorer attaches references after completion. For an explicitly separate scoring tree, use `--save scores/factor/fxtext7.json.gz` in place of `--require-identical` and run the first analysis with `--root scores`. Pass `--root scores --panel text` to the second. Preserve the original scores and inspect all changed readings before inferring replication.
