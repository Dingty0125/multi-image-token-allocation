# Replication on additional receipt pairs

## What moves between the two tests

The earlier analysis used 36 pairs from CORD's test partition. After inspecting those estimates we fixed a test on all 186 pairs made by the same rule on CORD's training partition. These are different images, checked by file content, evaluated with frozen checkpoints. All 372 additional images had previously appeared in an exploratory task with eight receipts per display. Four of the 186 pairs had both images in a single earlier display. None of the 372 matches a test or development image from the paired experiment. No model weights are fitted in this work. This is a replication on new pairs within the same data source. It offers no guarantee about pretraining exposure or new domains.

Use the [four readings](PROTOCOL.md) and [rate schedule](RATES.md) with 384 original locations per image. Each question mentions one item cue and requests a total for either the receipt with it or the one without it. Every pair contributes two display orders, two cues and two polarities. Annotations helped construct the pairs and the visible cues. The retrieval pass gets the item text and images. It reads 48 retained positions per image and compares mean log likelihoods. The positive clause selects the larger value and the negative clause selects the smaller. The first slot wins a tie. The 3B decision is fixed across allocation policies, widths and both readers in this test. The score includes every mistaken choice.

Run from the code root with Python 3.11 or later. Prediction replay uses the standard library. Statistical comparisons require [NumPy](requirements-analysis.txt). Normal mode with assertions enabled is required for verification.

```sh
python -m analysis.choices
python -m analysis.receipt_rates --model 3
python -m analysis.route_envelope --unknown union
python -m analysis.competitors kheval3 kceval3 rktrain3
```

### Verify the decisions before opening grades

```sh
python -m analysis.choices --decisions-only
```

This command reads exactly two input tables. The [cue file](data/cue_scores.json.gz) contains the two Yes/No logits for each photo and the two mean log likelihoods for each receipt cue in display order. Each entry gives two choices in the positive then negative order. The [page file](data/preview.json.gz) contains the two per-page mean log likelihoods of each natural question. The decision routine uses the scores and polarity. It receives no answer, reference location or grade. The order of a constructed pair's prompts is known, so the files are suitable for reproducing decisions and unsuited for training a predictor of the target index. The option `--data PATH` also accepts a directory with just those two files. A separate test first copies them into an empty directory and checks the full list of choices.

Without the flag, the command opens the grade tables only after deciding, then verifies every recorded slot and prints agreement with the source annotations. The 3B and 7B photo previews differ on 88 of 1,088 requests. The test receipt previews differ on 12 of 288. Initial grids use the reader's own preview for those two tasks. The rate comparison fixes the 3B route for both models. The 834 document requests in this check use the longer 3B preview of 192 positions per page.

## Five planned contrasts

Files `data/receipts/rktrain3.json.gz` and the corresponding file for another reader hold the 49 grades per metric and the flags for each of 1,488 requests. `group` keeps the eight records together. `slot` is predicted. `annotated` is the corresponding reference slot. A record has `display` and `prompt` indexes in display-major order. `same_total` is true on both displays of each of two pairs with equal parsed totals. `fail`, `tie` and `cap` indicate a failed amount parse, a first-step logit tie or reaching the length limit without a stop token. They can overlap. Arrays follow [the rate convention](RATES.md). Every request contributes to the primary analysis.

The primary score is exact equality after the [money parser](rerun/programs/cord_design.py). It uses integer hundredths, optional currency markers and consistency checks on separators. The alternative is trimmed case-insensitive string equality. The parser can match some different strings. Use `--json` with `analysis.receipt_rates` for both grades, the detailed point counts, breakdowns and bounds.

Write D for M minus C. The two low endpoints use 96 positions in total, and nominal totals 384 or 96. The shared high endpoint has 384 positions and nominal total 384. We estimate the three D levels and the two paired high-minus-low changes. Resample entire receipt pairs 10,000 times with seed 261217. Use the 95th percentile of the maximum absolute standardized bootstrap deviation across five estimates. A reversal requires negative low, positive high and positive change, each with the simultaneous interval on the corresponding side of zero. Report two-sided sign-flip probabilities with Holm adjustment as a separate check. The primary family uses parsed scores on 3B. Each additional reader and scoring rule has its own family.

## Diagnostics using references after generation

`analysis.route_envelope` asks how far an endpoint contrast can move if the preview is replaced by an arbitrary set of choices with at most the observed count of errors. The same chosen image is used at both endpoints of a paired difference. Grades for capped outputs and first-step ties can be varied adversarially with `--unknown union`. This is a finite-sample bound on those flagged outputs. It does not cover unrecorded later ties or all changes from switching numerical implementations.

`analysis.competitors` compares the reference for the requested receipt with the reference for its counterpart. The two equal-total pairs cannot distinguish these events. It keeps 184 pairs for this analysis alone. T denotes a match to the target, R a match to the alternative and U a match to neither. At any one width and under either grading rule, the net number of M successes over C equals the excess of C over M in R plus its excess in U. U includes parse failures. The photo version uses the normalized VQA `multiple_choice_answer` with five or more matching annotators out of ten, including ties. These categories describe the final answer. They cannot identify the pixels that the model used.

## Regenerate from model outputs

The commands below print the GPU jobs and regrade existing results. The job planner only runs inference when explicitly given `--run`. The commands assume the local inputs under `work`. The choice export needs all five parent runs shown in the second command. It can be skipped when running only the receipt experiment. With `--require-identical` the regrader also compares the generated anonymous record with the stored record. For cross-hardware runs, omit the flag and compare both outputs separately.

```sh
python -m rerun.jobs rksm3 rktrain3
python -m rerun.jobs pheval3 pheval7 pceval3 pceval7 rktrain3
python -m rerun.receipt_rates rktrain3 --require-identical
python -m rerun.competitors rktrain3 --require-identical
python -m rerun.choices --require-identical
```

## Second reader and charged previews

```sh
python -m analysis.receipt_rates --model 7
python -m analysis.competitors kheval7 kceval7 rktrain7
python -m analysis.priced_menus --extra --full
python -m analysis.priced_menus --extra --literal --full
```

The 7B panel keeps the 3B predictions and recomputes its own priority lists. Each reader has its own five-contrast family. The [priced comparisons](RATES.md) use a separate family for this panel, with 42 contrasts for each scoring rule, three widths, seven contrasts and two readers. They charge the two 48-position previews individually for every request.

## Same-request comparisons

```sh
python -m analysis.switches rktrain3 --full
python -m analysis.switches rktrain7 --full
python -m analysis.overlap rktrain3 --full
python -m analysis.overlap rktrain7 --full
```

The `switches` program counts all transitions in D = M minus C from 96 to 384 positions. In each 3-by-3 table both axes use the order −1, 0, 1. A zero includes two correct answers or two failures. Rows index the low endpoint. Each change from −1 to 1 contributes two to the change in the sum of D. A move between a tie and a decisive answer contributes one in magnitude. The `pair_signs` table takes the sign after summing the eight D values for each pair. Its entries count pairs and do not have the units of the request-level table. Bounds for each off-diagonal corner use only the corresponding row total a, column total b and grand total n. The possible counts range from max(0, a + b − n) to min(a, b).

The `same` subset keeps only requests with unchanged endpoint grades for both B and O. The two `gain` subsets require B wrong and O right at both endpoints or at all four widths. The two `same_text` subsets impose that gain requirement and also constant text, generated length and stopping status separately for each ordinary arm at the indicated widths. Each row in `data/switches` records two integer equality classes per level in the order B, O. Class numbers start at zero independently for each request and arm. The old runs lack complete token sequences. These subsets use observed outcomes and do not identify a deployment rule.

## Repeated menu items

Pair selection ensures cue uniqueness within a CORD partition. Some item strings also occur across partitions. The `overlap` program uses only item strings retained by the public-index builder, reduced to the letters a through z and filtered to at least six letters. There are 39 selected development pairs and 36 earlier evaluation pairs. `cue` removes from the 186 new pairs those sharing a designated cue with an earlier pair. `menu` removes pairs sharing any such menu item with earlier pairs. `isolated` also requires that no other one of the 186 pairs contain a matching item. These nested filters retain 166, 97 and 67 pairs.

Each of 10,000 bootstrap draws samples the 186 original pairs with replacement, recomputes three conditional means for each of five contrasts and includes all 15 in the maximum absolute standardized deviation for a given reader and score rule. The seed is 261223. Overlap was examined after the initial aggregate results. The labels in `data/overlap.json.gz` identify three membership flags and a connected component in the graph linking image pairs by shared items. The largest component is omitted for a point comparison. The minimum omission count is the fewest pairs whose deletion can bring a given sample estimate to zero or reverse its sign. Sort contributions along the observed direction and subtract the largest first. Keep at least one pair. A null means no allowed deletion can reach the boundary. This check is limited to the recorded menu strings. It cannot certify disjoint merchants, templates or pretraining examples.

## Additional reconstruction commands

```sh
python -m rerun.jobs rksm7 rktrain7
python -m rerun.receipt_rates rktrain7 --require-identical
python -m rerun.competitors rktrain7 --require-identical
python -m rerun.switches rktrain3 --require-identical
python -m rerun.switches rktrain7 --require-identical
python -m rerun.overlap --require-identical
```

The first line prints the additional plan. Execution follows the GPU setup instructions. The other commands assume access to the local runs or the prepared receipt index. The overlap export is independent of grades.
