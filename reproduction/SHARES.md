# Moving two kinds of attention probability separately

A picture can receive more attention because the model puts more probability on all images or because the split between pictures changes. This diagnostic tests the two changes separately in Qwen2.5-VL-3B. It uses the original 136 pairs of photographs and 36 pairs of receipts with constructed instructions. It covers 1,088 photo requests and 288 receipt requests. These are separate from the 186 additional receipt pairs and from questions on original document pages.

## Reproduce the estimates

Install the [analysis dependencies](README.md). Direction comes from two recorded preview scores and the polarity of the visible cue. The code verifies these decisions before joining the grades from the two implementations. It retains all 86 photo and eight receipt selection errors.

```sh
python -m analysis.share_swap
python -m analysis.share_swap --exact
python -m analysis.share_swap --json
```

For [new inference](RERUN.md), start with the development inputs for both programs. Inspect the reversed batches, full masks, changed answers and unmodified diagonals before using the evaluation sets. The commands below print the job plans. Apply the execution steps in the inference guide to each stage. The last two commands grade the resulting logs. To require identical numerical records after JSON decoding, append `--require-identical` to each grading command. Differences can arise from hardware and numerical execution. Retain them.

```sh
python -m rerun.jobs mhck3 thsm3 mcck3 tcsm3
python -m rerun.jobs mheval3 theval3 mceval3 tceval3
python -m rerun.share_swap theval3
python -m rerun.share_swap tceval3
```

## Intervention

Use three ordinary prefixes with 36, 144 or 252 of 288 visual positions on the selected picture. The other picture receives the remainder. Physical locations, values, keys, positions and all text at the start of the question stay with the recipient. At each layer, head and unmasked question query, compute a reference row on each unmodified trajectory. Write *v* for total visual probability and *r* for the selected picture's fraction of that probability. The probabilities of the selected picture, other picture and nonvisual keys are then *vr*, *v*(1 − *r*) and 1 − *v*. The last group includes separators and visible text. The implementation uses log sums, FP32 normalized probabilities within each recipient group and both terms of each binary softmax.

For the following three transfers the recipient uses 144 positions per picture. A donor uses 252 on the selected picture and 36 on the other. The reference column marked self uses the unaltered trajectory with the recipient's physical support.

| Read | Source of *v* | Source of *r* |
|---|---|---|
| B | Self | Self |
| R | Self | Donor |
| T | Donor | Self |
| J | Donor | Donor |

These interventions run from the question through the first answer prediction. After that the recipient generates with its own cache and ordinary attention. The donor contributes group probabilities during prefill only. It can encode content. A 144/252 transfer touches 396 distinct visual locations across its two masks. This counts the union of locations. R and T need the two untreated references and a separate recipient branch that evolves as probabilities are modified. The implementation batches nine rows per mode, including three untreated diagonals in each transfer mode. For a first-slot selection, row 5 reads reference probabilities from rows 4 and 8 while keeping its own distributions within each group. Neither the union size nor the number of references measures elapsed time. Equal nominal sums of multipliers in the main study do not constrain *v* in this way.

The untreated endpoints I and O put 36 and 252 positions on the selected image. A prime reverses the recipient and donor in the preceding table. Jminus uses support 36 and donor 252. Jplus uses support 252 and donor 36. H is an additional balanced read with constant 7 to 1 multipliers during question prefill. It takes no donor input. M uses the same initial split and nominal ratio in the separate implementation through generation. Arithmetic and scheduling can also change.

## Comparisons and diagnostics

The primary family has 12 contrasts. It compares O, R, T and J against B, R against T, the interaction J − R − T + B, O against each primed transfer, J against its primed version, Jminus against Jplus, and J against I. The matched family has eight contrasts. It compares H against M, R, J and T each against H, and the change H − M after subtracting the balanced implementation offset. Its three remaining entries are offsets at I, B and O, measured as the transfer implementation minus the regular weighting implementation on the same unmodified endpoints.

Confidence intervals use 10,000 whole-pair bootstrap draws with seed 261216 and the maximum standardized absolute deviation within each family and source. The main sign-flip sensitivity is exact for these binary grades. The matched analysis uses 100,000 shared draws in original pair order with the same seed, plus the observed arrangement. Sign and sign-flip tests each use Holm adjustment within the family. The exact string rerun is an additional sensitivity.

In the JSON, grades are in display order on a 3 by 3 grid. The row indexes physical count for image zero. The column indexes donor count or the corresponding nominal allocation. A choice of image one reverses both axes. The `movement` table gives mean total variation of the three probabilities, signed changes in the selected, total and conditional shares, then the attained total and conditional shares. It averages first over heads, layers and question queries or just the last query, then over requests. First-token and string changes compare each altered balanced read to B. The drift entries compare untreated I, B and O across the two implementations. Report the size of each probability change alongside the accuracy effect. The observed interventions have unequal magnitudes, so a larger effect alone cannot establish greater sensitivity per unit of probability.
