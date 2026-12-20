# Choosing between preview and reading positions

This diagnostic uses 834 question records from 184 distinct ordered page pairs in 173 connected components. Components link shared document IDs, page IDs and page-byte hashes. It reuses the [rate study](RATES.md) requests. Pages enter in the original order. The reader receives the original question. The selector observes the question and each page independently. It ranks mean question log likelihood, with ties going to page one. Eligibility requires a nonempty question and at least one nonblank reference answer. Page annotation and reference strings are withheld from the selector and generator. The separate grading and diagnostic checks use those labels. The selector can and does choose the other page. Keep those cases.

## One decision, two readers

Charge each post-merge image position passed to the language decoder, counting repeated appearances. B spends everything on a balanced read. S previews 96 positions per page, L previews 192 per page. Each uses an ordinary 7 to 1 allocation for the subsequent read. The two candidates are scored in a single batch with one page per row. The preview uses 3B in both cases, and the two readers use their own spatial rankings. This table gives **retained reading positions** after paying for both previews.

| Charged positions | B | S | L |
|---:|---:|---:|---:|
| 384 | 384 | 192 | — |
| 576 | 576 | 384 | 192 |
| 768 | 768 | 576 | 384 |

For each question retrieve the original score from the rate table using the chosen slot and reading width. For a budget where both preview methods fit, I reads the short preview's choice at the long preview's reading width. I spends 192 fewer positions. I minus L measures the change in choice at the narrow reading width. S minus I measures the return from reading 192 more positions with that choice. The sum equals S minus L on each request. This comparison holds a series of recorded actions fixed. A new run with different batching can produce different grades.

Each component receives equal weight after averaging within component. Use one family of 25 paired simultaneous intervals per scoring rule, 10,000 draws with seed 261221. Eleven contrasts for each of two readers share the same bootstrap with the change in annotated-page matches, slot disagreements and short-preview ties. The precision of any constant term is left unspecified. Each flagged grade can range over the unit interval in a separate check on the sample mean, using the same value when a pair of policies selects the identical output.

## Single-request implementation

The second experiment uses only the 3B model. For timing, take the first two pages and original question of 32 development components. The annotated page is outside the first two for 19 of the 32 requests. The answer might still appear in those pages. Do not score accuracy on this set. Warm all nine paths on the first group, then run four balanced repetitions per group with opposite orders. Each starts from images in CPU memory after resizing. Synchronize CUDA at stage boundaries. The measured path includes computing both vision feature arrays, saliency when needed, question text, scoring and choosing the page if required, constructing the reader input, prefill and three incremental steps. The fourth decision is reached even if a stop occurred earlier. Weights, disk input, image decoding, resizing and final logging are outside the timing.

For each path average within group first. Report time to first logits, time through four token decisions and peak CUDA allocation above the starting level. Use 24 simultaneous intervals with seed 261223. Report the reader's key and value tensor bytes at prefill separately. The preview does not store a generation cache. Costs are specific to one software path and device. Matching decoder positions does not match encoder executions, extra language inputs, transfers, kernels, bytes or time.

For answer quality, run all nine paths on the 834 evaluation requests to stop or the 32-token cap. Reuse vision features within document and each preview once per question. Run each question and reader mask singly, with ordinary attention, without prefix sharing. The ninth arm reads both pages in full (1,536 positions). Compare the eight limited reads against the earlier batched runs. Compare the dense path against the earlier ordinary single-question dense control. Report exact string changes, graded changes, ties and truncated generations. For each scoring rule use one family of 16 contrasts, consisting of eight differences and their eight paired changes from the earlier runs. The seed is 261224.

The default string rule in the [dataset authors’ evaluator](https://github.com/rubenpt91/MP-DocVQA-Framework/blob/master/metrics.py) lowercases and trims each string. It assigns zero to an empty prediction and to the literal `none`, even when the latter appears among the references. Both grades use this convention. For other predictions, ANLS keeps the largest similarity at or above 0.5 across references. Each similarity is one minus Levenshtein distance divided by the longer string length. Exact agreement requires equality to a reference. The [reserved response analysis](GALLERY.md) repeats the 16 contrasts for both grades when treating `none` as ordinary text in both the single-request panel and its paired earlier comparisons.

## Repeated inputs

There are 831 distinct combinations of ordered page bytes and question digest. Three combinations occur twice. In each case the two annotated pages differ, and the two references can also differ. Retain every row for the primary comparisons. The repeated-input check reweights to one average per distinct input within each component, drops all six repeated rows or selects one record per duplicate pair in all eight ways. It uses the same choice of record across every policy and recomputes the component means. The reported ranges are deterministic sensitivity calculations on the sample. The compact record contains only row positions and equality counts for this analysis.

## Commands

Recompute the measurements from the included grades and development traces.

```sh
python verify.py --strict
python -m analysis.checked_preview
python -m analysis.preview_width
python -m analysis.execution ptdev3
python -m analysis.execution paeval3
python -m analysis.repeats
python -m rerun.payload
```

The first command verifies the full package. The second verifies the order of each joined file against a joint record made from the raw input joins, then runs all the preview, timing and sensitivity summaries. The individual analysis commands print separate summaries and assume that the order has already been checked. Component numbers, annotation positions and long-preview choices alone cannot identify a question. A test swaps two anonymized rows with matching public columns and different short choices. The order check rejects the altered export.

The last command checks the archived cache record against the program digest and computes tensor sizes without loading a model. For a [fresh run](RERUN.md), inspect both plans, then stage and verify the public inputs for pages and both readers. The first two commands below print the dependency plans.

```sh
python -m rerun.jobs pwsm3 pweval3 kdeval3 kdeval7
python -m rerun.jobs ptsm3 ptdev3 pasm3 paeval3
```

Execute on a CUDA host after obtaining the inputs. The cache check loads the 3B model separately on the first development pair, checks each of 36 layers on nine paths including three append operations, and compares its record with the archived one. The launchers reuse completed jobs with matching files.

```sh
python -m rerun.inputs verify pages 3b 7b
python -m rerun.inputs index pages
python -m rerun.jobs pwsm3 pweval3 kdeval3 kdeval7 --run
python -m rerun.jobs mpdev3 --run
python -m rerun.payload --run
python -m rerun.jobs ptsm3 ptdev3 pasm3 paeval3 --run
python -m rerun.preview
python -m rerun.execution ptsm3 ptdev3 pasm3 paeval3
python -m rerun.repeats
python -m rerun.align_preview
```

The last command rebuilds the original joins on question identifiers before accepting the six anonymous inputs. It checks each file against its regenerated contents and records digests for their exact order. The check catches incidental reordering against this record. Correct upstream alignment still depends on the original joins. The combined, preview and repetition analyses can read fresh exports with `--data work/graded`. Both execution commands for analysis take `--data work/graded/execution`. Preserve the original controls if changing the inference layout. Trace consistency, grades and timings are separate checks.
