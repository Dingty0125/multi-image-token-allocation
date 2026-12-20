# A paired reading of the same cues and a new set of questions

Does changing only when the key weights start reverse the recovery ranking? See the [earlier photo comparison](ONSET.md) and [original document questions](PAGE_ONSET.md). The follow-up uses Qwen2.5-VL-7B-Instruct. It fixes the decision rule before the two new evaluations. The earlier pattern on the familiar images motivated this experiment.

## Start with the records

Run from this directory with Python 3.11 or 3.12. The first five commands use the standard library. Neither weights nor image files are needed.

```sh
python -BS photo_choices.py
python -BS onset_example.py --photos familiar
python -BS onset_example.py --photos single
python -BS onset_example.py --photos familiar --exchange
python -BS onset_example.py --photos single --exchange
```

The first program calculates predictions from `data/photo_match/preview.json.gz` before opening the two grade files. Its optional `--choices-only` stops before that comparison. The input has the two Yes and No logits per displayed candidate. For a positive cue choose the larger Yes minus No. For a negative cue choose the smaller. Resolve ties toward the first displayed photo. Keep every error. Counts in this file are per displayed cue and each gives two requests of opposite polarity.

Use the historical preview for the 136 familiar pairs, including all four prompts in each of two displays (1,088 requests). The stored fresh logits on these pairs support a separate drift comparison. The 157 single-cue pairs have one positive and one negative prompt per display (628 requests). Use their new preview. The reference answer, target index and image IDs do not select an arm. The preview sees the ordered images and the cue from the user text. It spends 48 sites per image. The implementation generates the complete grid in both directions.

Use `--export P` or `--export Q` to produce a seven-column CSV from either example. P starts key weighting in the visual prefix. Q starts at the first token of user text. The two readings continue through decoding. [The movement guide](MOVEMENT.md) explains the linked 4 by 4 table and an alternative using two sets of marginal totals. The example script reports fractions for weighted effects, while the paper and the analysis module report points.

## Recompute the estimates on CPU

Install the analysis dependencies in [the main guide](README.md). Keep assertions enabled.

```sh
python -m unittest discover -s tests -p 'test_photo_match*.py'
python -m unittest discover -s tests -p 'test_photo_onset_example.py'
python -m analysis.photo_match
```

For each ordered display the two 3 by 3 grids use retained counts of 36, 144 and 252 on the first photo in the outer loop and assigned sums of 36, 144 and 252 in the inner loop. The second photo receives the complements to 288. The two axes are independent. Position 0 is the first cell. Both halves keep the same three unit-weight diagonals.

| Preview chooses | B | O | M at P | C at P | M at Q | C at Q | Opposite O |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 4 | 8 | 5 | 7 | 14 | 16 | 0 |
| Second | 4 | 0 | 3 | 1 | 12 | 10 | 8 |

The two gzip files in `data/photo_match/` are `fmseen7.json.gz` (familiar) and `fmnew7.json.gz` (single). Each carries an ordered list of examples. The primary layout puts all nine P rows first for even ranks of a fixed hash order and all nine Q rows first for odd ranks. Exchange repeats each entire pair with the opposite layout. Scores in both exports use canonical order P then Q. Repeated readings never increase the sample size.

* `primary` gives the matched matrix (rows P, columns Q), counts, overall differences, and signed recovery. For a binary grade, a gain is a request with B wrong and O right. Count M minus C on those gains and divide by **all** requests, multiplying by 100. Every pair in one panel carries the same weight.
* `interval` covers the two starts and their paired difference Q minus P, in one family of six across the two panels. Take 100,000 whole-pair bootstrap samples with PCG64 seed 261419 in familiar then single order. For the common multiplier use rank 95,000 of the maximum absolute deviation divided by each column's bootstrap standard deviation. The code orders the squared quantities exactly. Constant terms receive no interval. A reversal requires strictly negative P, strictly positive Q and strictly positive difference by these limits. A positive difference alone means a shift toward M.
* `exchange` checks layout sensitivity. `previous` compares the older executions on the familiar displays. Both report gains kept, lost and added. Each effect uses anchors from that execution alone. The two layouts use the same pairs. Only the primary layout enters the simultaneous family.
* `flags` allows arbitrary binary grades at a tied first decision or cap, then at any tied decision or cap, over the six selected calls with shared B and O. Gain membership is recomputed. The ranges concern possible regradings of the recorded calls. They do not model a distribution of new decodes.
* `votes` applies each minimum number of nonempty normalized votes from 1 through 10. `exclude_opposite` requires the opposite allocation to fail. Its internal `success.B` counts requests solved by B or by the opposite O (722 familiar, 393 single) so either success excludes a gain. Use `primary.success.B` for observed B successes (677 familiar, 374 single). Subgroups split by display, prompt polarity, cue owner, layout, correct photo and preview mistakes. `unique_base` omits the three familiar pairs whose unmodified question recurs in the original inventory. These are descriptive checks.

The new panel changes the cue distribution. No contrast isolates a causal effect of changing the number of cues. Both panels use constructed questions. The new sample excludes images and normalized questions of the earlier inventory, including development. This check cannot establish absence from model training.

## Answering both clauses

This descriptive check followed the design of the paired study. It was specified during collection before inspecting either panel. It adds no significance tests. From this directory run the following with the standard library.

```sh
python -BS -m analysis.photo_complements
python -BS -m unittest discover -s tests -p 'test_photo_complements.py'
```

Each cue gives a positive and a negative clause targeting two different designated answers. Under `display` an arm must get both right within one display. Under `both` it must get both right in both display orders. Evaluate each requested clause separately before combining grades. The questions never supply each other with predictions.

An item improves when O gets every constituent right and B misses at least one. The `all_failed` count restricts those gains to B missing every constituent. For example, if B is right on one clause and wrong on the other and O is right twice, this is a gained item under the first definition only. P and Q count M successes minus C successes on the gained items. The same rules apply to the second batch layout, which is a repeat.

Each item contributes one decision per arm, including B and O shared across the starts. A fixed failure makes an arm fail the item. Otherwise any free constituent grade leaves the arm free. The range calculations enumerate these possibilities after allowing arbitrary binary grades at ties on any active step and caps. They recompute eligibility under every assignment. Use the count of image pairs to describe coverage. The multiple items belonging to one pair are related. Distinct designated labels rule out success by one unchanging response. The check does not tell which image the model used.

## Reading the two orders and checking the answer sets

Run `python -BS paired_checks.py` from this directory. These fixed-record summaries were chosen after review. They add no inference family.

* `separate` follows the earlier question rule. Keep a clause only when the balance B fails and joint assignment O succeeds separately in both orders. Require each control to succeed twice. The array gives the number of eligible clauses followed by M and C counts at P, then M and C at Q. The single-cue panel ties at Q. A different set qualifies under the four-answer rule, which requires O to succeed on all four prompts but allows B to solve up to three.
* `both` uses the four-answer items. It gives the forward and reverse direct switch counts, each followed by its minimum and maximum if any active tie or cap can take either grade. Identical anchor copies share a grade. A lost gain cannot be a switch.
* `disjoint` selects pairs with no nonempty normalized human answer in common across photos. Each row in `data/photo_match/answer_sizes.json` holds the sizes of the first set, the second set and their union, in the same pair order as the new grids. A smaller union than the sum indicates overlap. The output gives pairs, requests, gains and M minus C on those gains at P and Q. Only designated answers enter this comparison. The answer-set check is applied after computing the choices and grades. To regenerate the cardinalities from the original indexed annotations, run `python -m rerun.answer_sets --work work`. Without a `--save` path it compares the result with the supplied file.
* `half` checks whether the bounds put the movement strictly above or below half the gain. It computes the test with rational arithmetic before converting to percentages of gain. See [the summary guide](MOVEMENT.md).

## Regenerate from source assets

Use the [rerun guide](RERUN.md) for the original software, cached weights, assets and checks. The first command only prints the serial plan. It includes the earlier photo runs supplying shared masks and preview scores. The second command runs the plan on a compatible CUDA machine using a prepared work area. Keep a separate work area for a new run.

```sh
python -m rerun.jobs fmnew7
python -m rerun.jobs fmnew7 --work work --run
python -m rerun.check_photo_tokens --work work fmsm7 fmseen7 fmnew7
python -m rerun.photo_match fmsm7 --work work
python -m rerun.photo_match fmseen7 --work work --require-identical
python -m rerun.photo_match fmnew7 --work work --require-identical
python -m rerun.photo_match_preview --work work --require-identical
```

The last three comparisons are strict checks against archived exports. For a new run use `--save` with fresh output paths in place of `--require-identical`. Save all three in `PATH/photo_match/` under the names shown above and run `python -m analysis.photo_match --data PATH` and `python -BS photo_choices.py --data PATH`. Recheck all estimates after any discrepancy. An identical batch permutation on these inputs would not imply identical outputs in another environment.
