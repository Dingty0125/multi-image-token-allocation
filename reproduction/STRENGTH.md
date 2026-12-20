# Does the result depend on moving seven times as much to one image?

Use the [paired receipts](RECEIPTS.md) and [four readings](PROTOCOL.md). Each of 186 image pairs contributes eight requests. The same 3B preview supplies the predicted image in both readers. It made 16 errors in the 1,488 requests. We keep them all. References supply the original item names used to construct questions and the evaluation targets. Neither the target amount nor the annotated slot is passed to the allocation rule.

## Two directions, four ratios

K counts retained positions across both images. T is the total of the coefficients multiplying the exponentiated visual logits. These coefficients do not determine the realized fraction of attention. The two budgets retain 96 and 384 of the original 768 positions. We compare two schedules for T. The low endpoint is f1 when T = 384 and n1 when T = 96. Both schedules reuse n4 at K = T = 384. At each endpoint B splits both quantities equally. M changes the coefficients but keeps the balanced visual sequence. C changes the visual sequence but gives each image half of T. O changes both.

| Larger to smaller | Fraction | Selected keys in C and O at 96 | At 384 | Share index |
|---|---:|---:|---:|---:|
| 5 to 3 | 5/8 | 60 | 240 | 10 |
| 3 to 1 | 3/4 | 72 | 288 | 12 |
| 7 to 1 | 7/8 | 84 | 336 | 14 |
| 15 to 1 | 15/16 | 90 | 360 | 15 |

Each share index gives the numerator with denominator 16. The indicated fraction applies to the predicted image in the measured policy. Both directions are generated. The decoder uses one shared B and 24 other answers per endpoint, or 75 per request. Thus each reader produces 111,600 answers for the complete panel. Each reported accuracy uses 1,488 selected answers. The same baseline enters all four ratio comparisons. There are 31,248 comparisons to overlapping outputs of the earlier 49-answer experiment. The answer comparisons across layouts reuse the same requests.

## Recompute the measurements

Run from the code root with [NumPy](requirements-analysis.txt). Pick a reader with a file under `data/strength`. The commands use reader 3 as an example. Replace 3 with 7 for the other reader. The JSON form contains full precision estimates in units of one, unscaled counts, flags, drift, both grading conventions, arm means and the supplementary comparisons.

```sh
python -m analysis.strength skytrain3 --json
python -m analysis.strength_counts skytrain3
python -m analysis.strength_precision --model 3
python -m analysis.layouts --model 3
python -m analysis.reader_agreement --repeat 3
python -m analysis.finite_controls --extended 3 --full
python -m analysis.finite_controls --extended 3 --full --exact
```

Let D be the accuracy of M minus C. The primary family contains the two low D values, the common high D and both high-minus-low changes at all four ratios. A reversal needs a negative low D, a positive high D and a positive change with simultaneous support. The joint test requires this result at **both 3 to 1 and 7 to 1** at T = 384. The larger ratio alone cannot pass this test. A positive change in D need not imply a reversal or an improvement in O.

The separate supplementary family covers 12 O minus B contrasts, nine differences across adjacent ratios for fixed T and two triples with only one arm relaxed to 3 to 1. For the latter, M12−C14 compares a 3 to 1 coefficient change with a 7 to 1 change in positions. M14−C12 interchanges the strengths. The combined single-arm check requires both triples to pass. The adjacent comparisons only describe the tested strengths.

Resample whole image pairs 10,000 times and use simultaneous 95% bands based on the largest absolute standardized deviation for each family. Seeds 261226 and 261227 apply to the 20 and 27 contrasts. As a sensitivity analysis flip whole pairs jointly 99,999 times and include the observed arrangement. Use seeds 261228 and 261229 and adjust two-sided values with Holm's method. A constant column has no sampling band. Parsed amount accuracy is primary. Normalized exact string matching uses a separate family. Readers share the same observations and have separate families.

The precision check uses the same seeds with one million draws per family to estimate the 95th percentile of the maximum deviation. It computes the standard deviation of a bootstrap mean directly as the sample vector’s Euclidean distance from its mean divided by the number of groups. It checks all 20 main, 27 supplementary and 30 finite comparisons for each grading rule. This diagnostic addresses simulation precision only.

## Three different stress tests

1. **Observed batch layouts.** Repeat the 7 to 1 contrasts at all endpoints. For each response, permit either observed grade across the two layouts. In the wider bounds, permit any grade on a capped output or a recorded tie. The first run recorded only first-step ties. The repeat includes later steps. The selected bounds keep the actual preview. The outer bounds permit up to 16 mistakes in any locations relative to the annotated image. The same orientation must hold at both widths of a paired change. These are ranges of net counts on the sample. Divide by 1,488 to obtain score differences. They cover neither arbitrary kernels nor unseen data.
2. **One matched example.** In the first layout, one particular request had B wrong, O correct and a strict C-to-M switch in parsed accuracy for both readers. We identified it after seeing the old results. The repeat uses the same group 50 and position 7, counting from zero. Read each vector in B, M, C, O order. A change here does not replace the full-panel test.
3. **Answer-informed alternatives.** The [finite comparison](ASSIGNMENT.md) gives the opposing arm its highest grade separately on each request. Three choices include B and both directions of 7 to 1. Nine include B and both directions of every tested ratio. C−UM and M−UC keep the predicted 7 to 1 action on the first side. The opposing upper bound uses the reference answer. This tests whether even a perfect assignment within that finite set could close the gap. It supplies no deployable router. A separate 30-contrast family per reader and grade uses 10,000 paired draws with seed 270103. Both C−UM at f1 and M−UC at n4 must have positive lower limits for the joint nine-choice claim.

## Regenerate predictions

Follow [the setup guide](RERUN.md) for model and receipt assets and the earlier checks. The planner prints dependencies without `--run`. Check the development pair on each reader before the larger run. All nine native masks at both widths have a direct comparison for each of eight requests. Examine text, grade and first-token changes. Cross-device comparisons can differ. The second set of commands launches inference and then regrades it. Omit `--require-identical` to keep a new export for a separate comparison.

```sh
python -m rerun.jobs skysm3 skytrain3
python -m rerun.jobs skysm3 --run
python -m rerun.native_check skysm3
```

```sh
python -m rerun.jobs skytrain3 --run
python -m rerun.strength skytrain3 --require-identical
```

For 7B, the initial development run failed its direct comparison with the default attention implementation. One of the 144 cosine similarities was 0.98919, below the 0.99 threshold. On that input the default batch and ordinary singleton also differed (cosine 0.98641). We revised the development control after this failure. The second 7B check uses both the default and the matching math implementation for direct reads. It requires a cosine above 0.99 and matching first choices for every math comparison. All default comparisons at or below 0.99 must also retain the first choice. Both controls are kept. The original 3B check and the full strength inference program are unchanged.

| Reader and direct control | Minimum cosine | First choice changes | Changed strings | Length changes | Different parsed values | Changed amount grades | Changed exact grades |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3B default | 0.99996 | 0 | 5 | 1 | 3 | 0 | 1 |
| 7B default | 0.98919 | 1 | 8 | 3 | 7 | 0 | 1 |
| 7B math | 0.99471 | 0 | 10 | 4 | 9 | 1 | 1 |

Each row compares 144 unweighted inputs on the same development pair. Two different parsed totals can both be wrong. A change in the binary amount grade requires a change in correctness. No comparison here switched between parse success and failure. The matched math result only checks the selected execution policy. Identical first tokens can lead to different final answers. This comparison does not certify equivalence to an arbitrary server implementation.

To recompute those counts from each completed development run, use the corresponding command.

```sh
python -m rerun.amount_changes skysm3
python -m rerun.amount_changes skysm7
```

The 7B run additionally needs its own checkpoint and the same 3B preview records. Regrading saves outputs under `work/graded/strength`. The default analysis reads the included `data` tree. To study a different run, use a separate copy of the code and keep the matching receipt, choice and strength records together.

## Inspect the 7B control failure

The [numerical record](data/strength/development.json) includes the first attempt's configuration digest, the amended configuration digest, the diagnostic program and log digests, four first-token comparisons and two direct comparisons of final answers. The first run stopped at the required cosine check and wrote no completed block. The original discrepancy remains a failure. The second check uses a separate development-only program. Neither check replaces the full four-ratio runner.

```sh
python -m rerun.diagnose_strength archive
python -m rerun.diagnose_strength original
python -m rerun.diagnose_strength probe
```

The last two commands print the respective GPU invocations. The optional original check requires the earlier 3B and 7B receipt smoke inputs and runs with `python -m rerun.diagnose_strength original --run`. It uses a separate output directory and can exit with the same assertion failure. Do not use that directory as the input to the matched comparison. To run the revised development comparison and the separate first-choice probe, use the commands below with the cached assets. The probe creates a new log and refuses to overwrite an existing one. On each flagged input it additionally tests the ordinary singleton at that mask. No extra grades are added to the larger panel.

```sh
python -m rerun.jobs skysm7 --run
python -m rerun.native_check skysm7
python -m rerun.diagnose_strength probe --run
python -m rerun.diagnose_strength join --require-identical
```

The join checks every displayed mask and question against the corresponding saved first choices and cosine similarities rounded to eight decimal places. It also reconstructs the first configuration digest from the amended one. Omit `--require-identical` when checking a new software stack against its own probe. Different hardware can affect this control.

