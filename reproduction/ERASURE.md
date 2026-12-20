# Does a weighting decision tell the reader which image to use?

From the reproduction directory with the analysis environment active, run

```sh
python -B -m analysis.erasure
python -B -m unittest discover -s tests -p test_erasure.py
```

This is a retrospective replay of the paired 288-site runs described in [ONSET](ONSET.md) and [HINT](HINT.md). There is no new model call. Both starts use the earlier, separate nine-row batches. Never join their gains to the later 18-row runs. The labels `mheval7` and `mheval3` denote Familiar, `mceval7` and `mceval3` the CORD test split. Digits denote reader size. The two readers in a dataset see the same pairs but make their own predictions.

## Linkage

Each ordered display has two cues and two polarities per cue. Each physical item is requested twice, once per cue. Read the slot from the original preview, including errors and first-slot ties. Keep the original requested target for grading only. The bare generation contains both images in the same order and the same question and answer instruction, with no selection clause. Its physical row depends on the stored slot and the policy. Both members of an opposite-polarity test can refer to the same generation. A row is never decoded again for another target.

The anonymous inputs are `data/grids/*.json.gz`, `data/onset_history.json.gz` and `data/erasure.json.gz`. Use the four named grids only. Original grades for P and Q are `whole_prefix` and `score`. The first supplement carries extra original flags. In the last file each panel has a canonical grid digest and one entry per group and display. Read `whole` as two P grade vectors in physical item order, and `cap` and `tie` as P and Q flag vectors in that order. Each has nine columns. The two Q grade vectors are in the first two original rows' `bare` fields, duplicated in reverse order on the next two requests. The target item is the cue number XOR polarity, independent of display. For B, M, C, O read zero-based columns (4,5,7,8) when the preview selects the first position and (4,3,1,0) otherwise. Diagonal B and O copies agree across starts. M retains the same ordered sites as B for both choices.

After redoing the physical histories according to ONSET, export both supplements to **one** separate directory. These commands require all four model outputs, dependencies and indexes. The module command at the top reads the bundled files. To analyze your separate copies, use the last command below.

```sh
python -B -m rerun.onset_export --work work --output work/graded-onset --require-identical
python -B -m rerun.erasure_export --work work --output work/graded-onset --require-identical
python -B -c 'import json, pathlib, analysis.erasure as e; print(json.dumps(e.analyze(pathlib.Path("work/graded-onset")), indent=2))'
```

The equality options verify identical records. Omit them for a comparison with different numerical outputs, using a fresh directory. The analysis still checks the historical group counts, missed previews and linkage. If these checks fail, investigate the discrepancy before comparing scores.

The routine checks disjoint normalized reference labels, the same packed bare user tokens across orders, the M site masks and the Q grades. Physical items are dataset examples. Selection clauses use cues from their construction. No requested slot substitutes for a mistaken preview.

## What the counts mean

Each triple gives observed, attainable minimum and attainable maximum for a scalar on the recorded groups. A flagged call has a tied first token or reaches the generation limit. For bare calls enumerate the possible grades against **both** distinct labels as (1,0), (0,1) and (0,0). Apply the same choice on all lookups. In a given arm, start and order there are at most two distinct rows in use. Sum local extrema across displays and subtract opposite endpoints across disjoint control calls. The resulting bounds are attained separately. Some intervening integers are impossible. B and O levels are each stored once. Original flag intervals keep the recorded eligibility fixed, even for a flagged anchor. These checks do not resample groups.

* `levels` counts correct replies on all requests or on original B-wrong, O-right requests, under each wording. `MP` and `MQ` denote M at P and Q. `CP` and `CQ` follow the same convention.
* `contrasts` subtracts C from M at PP, QQ and QP. The shift is QQ minus PP. Change subtracts the full wording from bare. Bare counts on original gains need not themselves be gains. On 7B Familiar the 134 original gains give 39 minus 84 at PP and 84 minus 42 at QQ after deletion. Reselecting 175 bare gains would instead give 143 minus 57 at QQ.
* `links` gives both, original only, bare only and neither for each arm on the same gains. The swap predicate requires C alone at P and M alone at Q. Its counts under the two wordings are 24 and 20 with eight in common on Familiar 7B.
* `opposite` pairs opposite polarities of one cue in a single display. Both items are requested. If every reply were invariant to the hidden choice, at most one could pass. Total correct minus the number of these units equals the number passing both minus the number passing neither. The order and pair counts deduplicate units passing both. `same_cue_both_orders` counts original pairs where at least one cue passes both ways in each display order.

Overlapping requests and orders do not create independent observations. The excess over the invariant ceiling diagnoses transmitted target information under an induced lookup policy. It includes the dependence on physical batch row. The design cannot isolate the effect of floating-point layout, estimate a share of the full-text effect, or establish a specific mechanism for recognizing visual evidence. The full prompt replaces an ambiguous one and changes sequence length and positions.
