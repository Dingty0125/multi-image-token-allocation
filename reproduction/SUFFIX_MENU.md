# Can another suffix weight keep the same corrections?

## Run on the recorded answers

From this directory use Python 3.11 or 3.12 with assertions enabled. All five commands below run on the CPU with the standard library and no downloads.

~~~sh
python -BS prefix_menu.py
python -BS prefix_menu.py --json
python -BS prefix_menu.py --export > weights.csv
python -BS prefix_menu.py weights.csv
python -BS -m analysis.mass11
~~~

The short readout shows the three evaluation panels together. The JSON readout includes calibration and all four panels as well. The last command repeats the calculations from the binary grade files, checks the overlap with the [eight readings](EIGHT_CHOICES.md) and computes all sensitivity checks and exact empirical radii. To feed it a new score tree call `analysis.mass11.analyze(Path("scores"))` with the four matching exports in their original relative paths.

## What the columns mean

The question chooses an image from a preview of 48 locations per image. Presence uses the larger score, absence the smaller score, with ties going to the first image. The program reconstructs the two choices per cue from 2,110 score pairs in a process that sees only those scores. The table includes all 166 mistaken choices. They are identified using the cue assignment after the choice.

Each request has a binary correctness grade for each reading. A hit means agreement with the designated answer under the fixed normalization. O (111) keeps 252 locations on the predicted image and 36 on the other with a multiplier of one on every key. The column called reallocated (101) keeps those same locations and suffix multipliers but makes the sums of the multipliers on the image keys equal at prefix queries with full visibility. Partial visibility still matters. The three bits indicate which image gets more positions, more nominal prefix weight and more nominal suffix weight, respectively. A one favors the prediction and a zero gives equal allocations on that axis.

All eleven remaining columns use the same 144 locations per image and unit prefix weights. The integer after `s` gives the sum of the assigned suffix multipliers on the predicted image. Each of its image keys gets the multiplier s/144. Each key of the other image gets (288−s)/144. Zero excludes a side from direct suffix lookup. Its prefix can still influence the answer. Actual attention depends on logits. Equal assigned sums need not give equal attention. The reference B (000) is s144 and the original 001 is s252.

**Kept** counts the requests that B misses and O answers correctly on which the tested reading also succeeds. **Miss** counts the other such requests. **Saved** and **Dropped** count successes gained and lost on those requests relative to s252. Together with the ordinary hit totals these distinguish a change in the number of correct answers from a change in which errors were repaired.

## Calibration and hindsight

* Keep ranks a single setting by corrections kept, breaking ties by total hits.
* Total reverses these two criteria.
* Clause applies the Keep ranking separately to presence and absence. It uses only the known clause type to pick between these settings on the evaluation requests.
* Remaining ties favor the setting closest to 144, then the smaller setting. Each request has equal weight. Calibration uses grades on all 136 Familiar pairs. None of the three rules updates the model. Their evaluation uses the remaining 557 disjoint pairs, whose outcomes on earlier menus were known.
* Any takes a maximum across the eleven answers on each request using its grade. It is an upper bound on the successes of any rule confined to those recorded answers, even one using per-question features or the reference. It is unavailable to a reader without grades. It does not bound other weights, other masks, or changing the prefix.

The three calibration rules and Any are computed on demand. The CSV stores only the identifiers, polarity and thirteen binary grades. A custom CSV must have the header printed by `--export`, unique request identifiers, nonempty group identifiers, two stages named `calibrate` and `evaluate`, and a single stage per group. Supply both polarities (`with`, `without`) during calibration. The custom table readout omits preview and stability checks.

## Sensitivity

For each of the eight evaluation contrasts, sum the contributions within each image pair. Draw as many whole pairs with replacement as were observed in that panel, independently across panels. The histogram includes zeros. The smallest integer radius covering at least 159/160 of each resulting empirical distribution around its observed total gives at least 95% simultaneous empirical mass by a union bound. A reported sign also requires strict agreement after freeing all active-step ties and exhausted generations on the original gain identifiers. These are separate requirements. Neither protects against choices influenced by earlier experiments.

The second envelope recomputes gain membership under each allowed grading, sharing every physical answer across its uses. Deletion drops requests with flags on the two anchors or on any of the thirteen actions. The selected weights stay fixed in all of these checks. The leave-one-pair-out counts show how often dropping a single calibration pair changes the choices.

See [the schema](SCHEMA.md#eleven-suffix-weights) for physical coordinates and links to earlier readings.

## Coverage as more settings become available

Run `python -BS -m analysis.suffix_sets` to count overlap and failures in nested menus. Each comparison has the same original corrections. Start with 252, add 36, then 144, then the pairs (72, 216), (18, 270), (9, 279) and (0, 288) in order. Adding 144 leaves coverage unchanged on the original gains. The first two actions give four cells, succeeded by both, only 252, only 36 or neither. The label `reverse_only` in this file concerns only these two actions. The same name in the full sweep means that all successful actions have s below 144.

The `positive` array counts corrections missed by every finite, strictly positive nominal ratio greater than one in the menu. Its entries give the count, lower and upper values with fixed eligibility, then lower and upper values when eligibility is recomputed. These four actions are physically distinct from both anchors. The flag bounds therefore allow the set of possible miss indicators and the set of possible eligibility indicators to vary independently.

The `examples` array uses positive artificial sums of exponentiated logits over nested sets of keys. The three values are ordinary image odds, odds under equal counts and unit weights, and the ratio needed to make the latter match the former. These illustrations do not use measured attention. The counts on the four-action menu do not require matching attention. No prediction rule or further family of sampling tests was selected with these extra calculations.

## Recreate the readings

Start from a clean working directory with [the pinned GPU environment and permitted inputs](RERUN.md). Keep answer keys, scores and earlier outputs away from inference. The preparer builds the three question manifests using the photo index. The worker uses these manifests and the pinned input assets. The scoring step writes references only after checking completion. Keep all raw materials private.

~~~sh
python -m rerun.inputs list photos 7b
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs sweval7
python -m rerun.jobs swsm7 --run
python -m rerun.check_mass11_tokens --work work swsm7
python -m rerun.mass11 swsm7 --work work
~~~

Review the ungraded pair, both layouts, the independent replay and tokenizer confirmation. Check the memory, free space and execution time before the full run. The original worker limits were 600 and 7,200 seconds respectively. Monitor these separately from the launcher.

~~~sh
python -m rerun.jobs sweval7 --run
python -m rerun.check_mass11_tokens --work work sweval7
python -m rerun.mass11 sweval7 --work work --require-identical
~~~

For separate grades replace the last flag with `--save scores/mass11/sweval7.json.gz`. The primary order within each pair is fixed. Only the development example also exchanges the two half batches. For the cross-run check gather the three previous scored work trees ([Familiar and Single](EIGHT_CHOICES.md), [Two cues](FACTOR.md), [U](HINT.md)) under a common directory called `earlier`. Preserve all original manifests and reference files.

~~~sh
python -m rerun.mass11_link work earlier
~~~

Compare with `data/mass11/links.json`. Check each changed preview, selected action, grade, token sequence and trace separately. A matching grade alone cannot establish identical generation.
