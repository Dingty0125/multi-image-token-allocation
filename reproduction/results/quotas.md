# Page allocations with equal prefix sums

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Two meanings of equal weight on original two-page questions.](#neutral-levels)
- [Five of eight photo readings.](#eight-neutral)
- [Does the ordering depend on the suffix rule?](#neutral-tests)
- [Ties and stops on original questions.](#neutral-marks)
- [Shared readings at 7{:}1 across batches.](#neutral-traces)
- [Differences on 834 reference records.](#neutral-grades)

## neutral-levels

**Two meanings of equal weight on original two-page questions.** For Qwen 7B and SmolVLM2 (Smol), Ratio is the larger to smaller allocation when a bit is set. Grade A uses ANLS and E uses exact matches. The $n$ records where 111 improves on 000 span $g$ components. Scores are points averaged over 173 components. Kept is the amount of that improvement also recovered by each reading. It is zero for 000 and the full positive improvement for 111.

| Reader | Ratio | Grade | Gain / n | Gain / g | Overall / 000 | Overall / 001 | Overall / 100 | Overall / 101 | Overall / 111 | Kept / 001 | Kept / 100 | Kept / 101 | Kept / 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 7 | A | 258 | 117 | 60.56 | 60.55 | 72.84 | 73.39 | 75.39 | 2.72 | 16.17 | 16.81 | 18.22 |
| 7B | 7 | E | 199 | 97 | 44.93 | 44.54 | 60.17 | 60.54 | 62.12 | 2.13 | 18.89 | 19.53 | 21.02 |
| 7B | 3 | A | 207 | 105 | 60.56 | 61.00 | 69.34 | 69.90 | 70.39 | 1.38 | 11.78 | 12.25 | 13.30 |
| 7B | 3 | E | 139 | 81 | 44.93 | 45.66 | 54.51 | 54.41 | 55.12 | 1.39 | 13.27 | 13.36 | 14.49 |
| Smol | 7 | A | 260 | 131 | 30.30 | 28.63 | 44.29 | 44.46 | 45.23 | 3.24 | 16.51 | 17.69 | 19.33 |
| Smol | 7 | E | 5 | 5 | 0.84 | 1.12 | 6.18 | 1.24 | 1.47 | 0.00 | 0.69 | 0.40 | 0.74 |
| Smol | 3 | A | 217 | 117 | 30.30 | 29.92 | 38.81 | 39.68 | 40.59 | 2.20 | 12.62 | 13.58 | 15.10 |
| Smol | 3 | E | 4 | 4 | 0.84 | 1.45 | 1.61 | 1.13 | 1.42 | 0.00 | 0.69 | 0.40 | 0.69 |


## eight-neutral

**Five of eight photo readings.** Ratios compare the prediction to its partner in sites, nominal suffix sums and suffix multipliers per key. Only 111 skews prefix sums here. Count hits on 4,220 requests including calibration and corrections kept or missed on 522 gains.

| Bits | Sites | Suffix | Key | All | Kept | Miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 1 | 1 | 1 | 2596 | 0 | 522 |
| 001 | 1 | 7 | 7 | 3078 | 361 | 161 |
| 100 | 7 | 1 | 1/7 | 2856 | 409 | 113 |
| 101 | 7 | 7 | 1 | 3200 | 477 | 45 |
| 111 | 7 | 7 | 1 | 2937 | 522 | 0 |


## neutral-tests

**Does the ordering depend on the suffix rule?** Subtract the second code from the first in [neutral-levels](quotas.md#neutral-levels). Each grade has one family of 28 contrasts. Regrade gives separate fixed-sample bounds for all ties and caps. Bold marks differences whose two checks clear zero in the same direction. Drop removes all six repeated records.

| Reader | Ratio | Set | Rows | ANLS / Net | ANLS / Joint 95% | ANLS / Regrade | ANLS / Drop | Exact agreement / Net | Exact agreement / Joint 95% | Exact agreement / Regrade | Exact agreement / Drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 7 | All | 101-111 | -2.00 | [-4.11,0.11] | [-5.88,2.26] | -1.99 | -1.59 | [-3.73,0.56] | [-5.32,2.82] | -1.58 |
|  |  |  | 001-100 | **-12.29** | [-17.30,-7.28] | [-16.71,-7.38] | -12.24 | **-15.63** | [-21.06,-10.21] | [-19.43,-10.09] | -15.58 |
|  |  |  | 001-101 | **-12.85** | [-17.79,-7.90] | [-17.60,-7.68] | -12.77 | **-16.00** | [-21.45,-10.55] | [-19.87,-9.95] | -15.94 |
|  |  |  | 101-100 | 0.55 | [-1.08,2.19] | [-3.24,4.43] | 0.53 | 0.36 | [-1.38,2.11] | [-3.69,3.99] | 0.36 |
|  |  | Kept | 001-100 | **-13.45** | [-17.62,-9.28] | [-15.63,-9.91] | -13.38 | **-16.77** | [-21.66,-11.87] | [-18.56,-12.49] | -16.69 |
|  |  |  | 001-101 | **-14.09** | [-18.29,-9.90] | [-16.25,-10.35] | -14.03 | **-17.40** | [-22.43,-12.37] | [-19.18,-12.65] | -17.33 |
|  |  |  | 101-100 | 0.64 | [-0.25,1.54] | [-1.37,2.06] | 0.64 | 0.63 | [-0.34,1.61] | [-1.41,1.73] | 0.63 |
| 7B | 3 | All | 101-111 | -0.50 | [-2.68,1.69] | [-5.87,4.73] | -0.49 | -0.71 | [-2.79,1.37] | [-5.99,4.61] | -0.70 |
|  |  |  | 001-100 | **-8.34** | [-13.18,-3.50] | [-14.95,-1.82] | -8.37 | **-8.85** | [-14.44,-3.25] | [-14.87,-1.74] | -8.89 |
|  |  |  | 001-101 | **-8.90** | [-13.67,-4.12] | [-15.09,-2.33] | -8.93 | **-8.76** | [-14.34,-3.18] | [-14.17,-1.41] | -8.81 |
|  |  |  | 101-100 | 0.56 | [-1.43,2.54] | [-5.47,6.12] | 0.56 | -0.09 | [-1.65,1.47] | [-6.31,5.28] | -0.08 |
|  |  | Kept | 001-100 | **-10.39** | [-14.23,-6.56] | [-13.33,-6.86] | -10.42 | **-11.88** | [-16.28,-7.48] | [-14.54,-8.03] | -11.90 |
|  |  |  | 001-101 | **-10.86** | [-14.69,-7.03] | [-13.51,-7.14] | -10.89 | **-11.97** | [-16.44,-7.50] | [-14.62,-7.51] | -12.00 |
|  |  |  | 101-100 | 0.47 | [-0.23,1.17] | [-2.03,2.40] | 0.47 | 0.09 | [-0.59,0.78] | [-2.42,2.22] | 0.09 |
| Smol | 7 | All | 101-111 | -0.76 | [-2.67,1.14] | [-10.57,7.18] | -0.76 | -0.23 | [-1.19,0.73] | [-10.12,7.64] | -0.23 |
|  |  |  | 001-100 | **-15.66** | [-20.50,-10.83] | [-23.45,-5.68] | -15.70 | -5.06 | [-8.88,-1.24] | [-12.40,5.37] | -4.98 |
|  |  |  | 001-101 | **-15.83** | [-20.39,-11.28] | [-23.53,-5.58] | -15.89 | -0.12 | [-1.32,1.08] | [-7.93,10.02] | -0.12 |
|  |  |  | 101-100 | 0.17 | [-2.19,2.53] | [-7.73,7.70] | 0.20 | -4.94 | [-8.60,-1.28] | [-12.28,3.16] | -4.86 |
|  |  | Kept | 001-100 | **-13.27** | [-17.30,-9.24] | [-16.32,-8.94] | -13.31 | -0.69 | [-1.84,0.46] | [-2.40,0.55] | -0.69 |
|  |  |  | 001-101 | **-14.45** | [-18.46,-10.43] | [-18.39,-10.27] | -14.50 | -0.40 | [-1.16,0.35] | [-3.00,0.84] | -0.40 |
|  |  |  | 101-100 | 1.18 | [-0.12,2.48] | [-1.64,5.00] | 1.18 | -0.29 | [-1.17,0.59] | [-2.00,2.31] | -0.29 |
| Smol | 3 | All | 101-111 | -0.92 | [-2.47,0.64] | [-8.75,7.37] | -0.91 | -0.29 | [-1.17,0.59] | [-8.15,7.97] | -0.29 |
|  |  |  | 001-100 | -8.90 | [-13.23,-4.56] | [-17.59,1.61] | -8.96 | -0.16 | [-1.78,1.46] | [-8.45,10.75] | -0.16 |
|  |  |  | 001-101 | -9.76 | [-13.96,-5.56] | [-17.83,1.33] | -9.83 | 0.32 | [-0.89,1.54] | [-7.93,11.23] | 0.32 |
|  |  |  | 101-100 | 0.86 | [-0.95,2.68] | [-8.01,8.53] | 0.87 | -0.48 | [-1.54,0.57] | [-8.77,7.77] | -0.48 |
|  |  | Kept | 001-100 | **-10.43** | [-14.18,-6.68] | [-13.11,-6.49] | -10.49 | -0.69 | [-1.84,0.46] | [-2.52,1.55] | -0.69 |
|  |  |  | 001-101 | **-11.38** | [-15.05,-7.70] | [-14.32,-7.23] | -11.44 | -0.40 | [-1.16,0.35] | [-2.36,1.94] | -0.40 |
|  |  |  | 101-100 | 0.95 | [-0.38,2.28] | [-1.30,3.41] | 0.95 | -0.29 | [-1.17,0.59] | [-2.12,1.57] | -0.29 |


## neutral-marks

**Ties and stops on original questions.** All includes both orientations and copies of 000. Other rows use the five selected readings for the indicated ratio. First and Any count ties on the first or any active decision. Cap counts exhaustion without stopping. Free counts the union of Any and Cap. Inputs count distinct questions on ordered pages. Grades count affected calls after expanding references. Records and Groups count units with any affected call.

| Reader | Rows | Generations / Total | Generations / First | Generations / Any | Generations / Cap | Generations / Free | Affected units / Inputs | Affected units / Grades | Affected units / Records | Affected units / Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | All | 14958 | 418 | 999 | 18 | 1009 | 431 | 1009 | 431 | 152 |
| 7B | 7 | 4155 | 105 | 234 | 7 | 239 | 161 | 239 | 161 | 86 |
| 7B | 3 | 4155 | 125 | 275 | 5 | 276 | 183 | 276 | 183 | 99 |
| Smol | All | 14958 | 243 | 1377 | 93 | 1446 | 556 | 1446 | 556 | 164 |
| Smol | 7 | 4155 | 57 | 333 | 26 | 355 | 256 | 355 | 256 | 126 |
| Smol | 3 | 4155 | 70 | 332 | 24 | 352 | 232 | 352 | 232 | 114 |


## neutral-traces

**Shared readings at $7{:}1$ across batches.** Both includes seven common rows. Chosen includes the four selected by the preview. First-logit fingerprints are available for 000 and both directions of 111. Columns after each $n$ count differences. IDs uses active tokens. Gap compares the first top-two gap and Gaps compares the full sequence. Len. includes the stop decision. Flags have the meanings in [neutral-marks](quotas.md#neutral-marks).

| Reader | Rows | First logits / n | First logits / Diff. | Matched generated answers / n | Matched generated answers / IDs | Matched generated answers / Text | Matched generated answers / Gap | Matched generated answers / Gaps | Matched generated answers / Len. | Matched generated answers / First | Matched generated answers / Any | Matched generated answers / Cap | Matched generated answers / Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | Both | 2493 | 0 | 5817 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7B | Chosen | 1662 | 0 | 3324 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Smol | Both | 2493 | 0 | 5817 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Smol | Chosen | 1662 | 0 | 3324 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## neutral-grades

**Differences on 834 reference records.** For the rows in [neutral-traces](quotas.md#neutral-traces), count disagreements against the paired-start layout on each record, including repeats.

| Reader | Rows | n | First | Any | Cap | Free | Length | ANLS | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | Both | 5838 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7B | Chosen | 3336 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Smol | Both | 5838 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Smol | Chosen | 3336 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
