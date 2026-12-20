# All sites on the prediction and separate changes to weights

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Matched nominal suffix sums at two allocations.](#matched-s-counts)
- [What are the denominators?](#matched-s-sets)
- [One family of sixteen on evaluation requests.](#matched-s-family)
- [Additional contrasts in the same batch.](#matched-s-other)
- [X against the answer-dependent union.](#matched-s-any)
- [Which cues support the replacement comparison?](#aligned-policy-counts)
- [Exploratory comparisons on 591 cues supported by both passes.](#aligned-policy-family)
- [Should the predicted photo get every site?](#hard-photo-counts)
- [Requests and forfeited corrections.](#hard-photo-sets)
- [Five comparisons on evaluation photos.](#hard-photo-family)
- [All eight rules on original MP-DocVQA questions.](#hard-page-levels)
- [Which responses are uncertain?](#hard-page-flags)
- [Missed corrections in points.](#hard-page-forfeits)
- [Joint tests on two-page questions.](#hard-page-family)
- [Changing the two suffix multipliers separately.](#split-weights-counts)
- [Support and forfeited corrections.](#split-weights-sets)
- [Both paths and their interaction on the same 557 pairs.](#split-weights-family)

## matched-s-counts

**Matched nominal suffix sums at two allocations.** Every row uses the same 288-site budget. The prediction gets $k$ sites and nominal sums $u$ in the prefix, $s$ in the suffix. The partner gets the rest. Read as in [error-main](overview.md#error-main). The Flags columns count marked calls.

| Panel | Rule | k | u | s | Hits | Kept | Else | Fixed | Lost | Flags | Panel | Hits | Kept | Else | Fixed | Lost | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 000 | 144 | 144 | 144 | 677 | 0 | 0 | 0 | 0 | 27 | Single | 374 | 0 | 0 | 0 | 0 | 13 |
| Familiar | 001 | 144 | 144 | 252 | 803 | 98 | 67 | 165 | 39 | 17 | Single | 436 | 57 | 33 | 90 | 28 | 6 |
| Familiar | Keep | 144 | 144 | 288 | 841 | 109 | 108 | 217 | 53 | 10 | Single | 472 | 69 | 64 | 133 | 35 | 12 |
| Familiar | 100 | 252 | 144 | 144 | 735 | 106 | 8 | 114 | 56 | 14 | Single | 413 | 71 | 9 | 80 | 41 | 15 |
| Familiar | 101 | 252 | 144 | 252 | 811 | 124 | 59 | 183 | 49 | 19 | Single | 463 | 82 | 44 | 126 | 37 | 4 |
| Familiar | X | 252 | 144 | 288 | 846 | 123 | 94 | 217 | 48 | 14 | Single | 481 | 82 | 63 | 145 | 38 | 8 |
| Familiar | 111 | 252 | 252 | 252 | 751 | 131 | 0 | 131 | 57 | 16 | Single | 426 | 87 | 0 | 87 | 35 | 9 |
| Familiar | Z | 252 | 252 | 288 | 842 | 124 | 90 | 214 | 49 | 15 | Single | 478 | 84 | 58 | 142 | 38 | 10 |
| Two cues | 000 | 144 | 144 | 144 | 1,130 | 0 | 0 | 0 | 0 | 43 | U | 415 | 0 | 0 | 0 | 0 | 16 |
| Two cues | 001 | 144 | 144 | 252 | 1,342 | 153 | 114 | 267 | 55 | 31 | U | 497 | 53 | 40 | 93 | 11 | 21 |
| Two cues | Keep | 144 | 144 | 288 | 1,402 | 166 | 178 | 344 | 72 | 27 | U | 529 | 60 | 74 | 134 | 20 | 17 |
| Two cues | 100 | 252 | 144 | 144 | 1,259 | 175 | 19 | 194 | 65 | 34 | U | 449 | 57 | 7 | 64 | 30 | 13 |
| Two cues | 101 | 252 | 144 | 252 | 1,412 | 202 | 136 | 338 | 56 | 25 | U | 514 | 69 | 50 | 119 | 20 | 19 |
| Two cues | X | 252 | 144 | 288 | 1,454 | 206 | 182 | 388 | 64 | 24 | U | 540 | 69 | 74 | 143 | 18 | 9 |
| Two cues | 111 | 252 | 252 | 252 | 1,295 | 226 | 0 | 226 | 61 | 25 | U | 465 | 78 | 0 | 78 | 28 | 18 |
| Two cues | Z | 252 | 252 | 288 | 1,457 | 210 | 181 | 391 | 64 | 22 | U | 531 | 68 | 69 | 137 | 21 | 11 |
| Eval. | 000 | 144 | 144 | 144 | 1,919 | 0 | 0 | 0 | 0 | 72 | All | 2,596 | 0 | 0 | 0 | 0 | 99 |
| Eval. | 001 | 144 | 144 | 252 | 2,275 | 263 | 187 | 450 | 94 | 58 | All | 3,078 | 361 | 254 | 615 | 133 | 75 |
| Eval. | Keep | 144 | 144 | 288 | 2,403 | 295 | 316 | 611 | 127 | 56 | All | 3,244 | 404 | 424 | 828 | 180 | 66 |
| Eval. | 100 | 252 | 144 | 144 | 2,121 | 303 | 35 | 338 | 136 | 62 | All | 2,856 | 409 | 43 | 452 | 192 | 76 |
| Eval. | 101 | 252 | 144 | 252 | 2,389 | 353 | 230 | 583 | 113 | 48 | All | 3,200 | 477 | 289 | 766 | 162 | 67 |
| Eval. | X | 252 | 144 | 288 | 2,475 | 357 | 319 | 676 | 120 | 41 | All | 3,321 | 480 | 413 | 893 | 168 | 55 |
| Eval. | 111 | 252 | 252 | 252 | 2,186 | 391 | 0 | 391 | 124 | 52 | All | 2,937 | 522 | 0 | 522 | 181 | 68 |
| Eval. | Z | 252 | 252 | 288 | 2,466 | 362 | 308 | 670 | 123 | 43 | All | 3,308 | 486 | 398 | 884 | 172 | 58 |


## matched-s-sets

**What are the denominators?** Wrong counts preview mistakes and Marked counts requests with a mark on any of the eight readings. Correct and Errors refer to 000. Gains and Shared split Errors according to 111 right and wrong. Eval. excludes Familiar. All includes it.

| Panel | Pairs | Requests | Wrong | Marked | Correct | Gains | Shared | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 136 | 1,088 | 58 | 99 | 677 | 131 | 280 | 411 |
| Single | 157 | 628 | 42 | 55 | 374 | 87 | 167 | 254 |
| Two cues | 226 | 1,808 | 50 | 173 | 1,130 | 226 | 452 | 678 |
| U | 174 | 696 | 16 | 86 | 415 | 78 | 203 | 281 |
| Eval. | 557 | 3,132 | 108 | 314 | 1,919 | 391 | 822 | 1,213 |
| All | 693 | 4,220 | 166 | 413 | 2,596 | 522 | 1102 | 1,624 |


## matched-s-family

**One family of sixteen on evaluation requests.** The site changes are 101 minus 001 and X minus Keep. Difference subtracts the first change from the second. Net sums request contributions. Band has radius $r$. Below and Through give percentages at distance strictly less than and at most $r$. Regrade gives the range allowing all marked grades to vary and rebuilding the subsets. Sign requires strictly matching directions under both checks.

| Contrast | Set | -2 | -1 | 0 | 1 | 2 | Net | r | Band | Regrade | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sites at 252 | Kept | 0 | 10 | 281 | 100 | 0 | +90 | 38 | [52,128] | [73,112] | 99.62 | 99.70 | + |
| Sites at 252 | Else | 0 | 35 | 709 | 78 | 0 | +43 | 36 | [7,79] | [7,75] | 99.66 | 99.74 | + |
| Sites at 252 | Fixed | 0 | 45 | 990 | 178 | 0 | +133 | 56 | [77,189] | [87,175] | 99.68 | 99.73 | + |
| Sites at 252 | Hits | 0 | 87 | 2844 | 201 | 0 | +114 | 64 | [50,178] | [63,169] | 99.66 | 99.71 | + |
| Sites at 288 | Kept | 0 | 8 | 313 | 70 | 0 | +62 | 35 | [27,97] | [45,76] | 99.64 | 99.72 | + |
| Sites at 288 | Else | 0 | 25 | 769 | 28 | 0 | +3 | 22 | [-19,25] | [-28,27] | 99.54 | 99.70 | – |
| Sites at 288 | Fixed | 0 | 33 | 1082 | 98 | 0 | +65 | 44 | [21,109] | [20,97] | 99.66 | 99.73 | + |
| Sites at 288 | Hits | 0 | 50 | 2960 | 122 | 0 | +72 | 48 | [24,120] | [14,111] | 99.66 | 99.72 | + |
| Difference | Kept | 1 | 44 | 328 | 18 | 0 | -28 | 26 | [-54,-2] | [-64,0] | 99.67 | 99.77 | – |
| Difference | Else | 1 | 74 | 711 | 36 | 0 | -40 | 34 | [-74,-6] | [-102,17] | 99.67 | 99.75 | – |
| Difference | Fixed | 2 | 118 | 1039 | 54 | 0 | -68 | 43 | [-111,-25] | [-153,6] | 99.65 | 99.72 | – |
| Difference | Hits | 3 | 134 | 2897 | 98 | 0 | -42 | 52 | [-94,10] | [-155,48] | 99.68 | 99.73 | – |
| X minus 101 | Kept | 0 | 8 | 371 | 12 | 0 | +4 | 15 | [-11,19] | [-17,20] | 99.65 | 99.81 | – |
| X minus 101 | Else | 0 | 7 | 719 | 96 | 0 | +89 | 34 | [55,123] | [56,109] | 99.65 | 99.73 | + |
| X minus 101 | Fixed | 0 | 15 | 1090 | 108 | 0 | +93 | 36 | [57,129] | [47,123] | 99.63 | 99.71 | + |
| X minus 101 | Hits | 0 | 38 | 2970 | 124 | 0 | +86 | 42 | [44,128] | [30,119] | 99.65 | 99.72 | + |


## matched-s-other

**Additional contrasts in the same batch.** Net counts and regrading ranges on the evaluation requests. Correct restricts to successes of 000. No simultaneous resampling bands apply here.

| Contrast | Kept / Net | Kept / Regrade | Else / Net | Else / Regrade | Fixed / Net | Fixed / Regrade | Hits / Net | Hits / Regrade | Correct / Net | Correct / Regrade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| X minus Z | -5 | [-20,9] | +11 | [-23,32] | +6 | [-34,36] | +9 | [-40,44] | +3 | [-13,16] |
| X minus 111 | -34 | [-61,-22] | +319 | [294,348] | +285 | [233,326] | +289 | [236,329] | +4 | [-19,29] |
| Keep minus 001 | +32 | [19,48] | +129 | [91,158] | +161 | [115,201] | +128 | [71,185] | -33 | [-53,-4] |
| Keep minus 101 | -58 | [-76,-42] | +86 | [52,113] | +28 | [-16,68] | +14 | [-40,64] | -14 | [-34,7] |
| 101 minus 111 | -38 | [-64,-25] | +230 | [211,268] | +192 | [147,243] | +203 | [158,258] | +11 | [-8,35] |
| Z minus 111 | -29 | [-53,-22] | +308 | [284,348] | +279 | [231,326] | +280 | [233,328] | +1 | [-19,26] |


## matched-s-any

**X against the answer-dependent union.** The last comparison uses the eleven recorded equal-site readings in Section E.1. Signed counts subtract Any from X. Shared baseline calls receive the same grade.

| Set | Both | X alone | Any alone | Neither | Net | Regrade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kept | 296 | 61 | 19 | 15 | +42 | [5,55] |
| Else | 295 | 24 | 94 | 409 | -70 | [-183,-43] |
| Fixed | 591 | 85 | 113 | 424 | -28 | [-162,3] |
| Hits | 2390 | 85 | 233 | 424 | -148 | [-285,-115] |


## aligned-policy-counts

**Which cues support the replacement comparison?** Both includes cues seen only on the designated photo in each pass. Rest contains all other cues. Each cue contributes four requests, including incorrect preview choices (Err.). $G$ counts gains, $F$ counts errors of both B and O. Each rule keeps $g$ gains and repairs $f$ shared errors. Hits also include prior successes retained. Eval. combines the three panels.

| Set | Panel | Pairs | Cues | n | Err. | G | F | Keep / g | Keep / f | Keep / Hits | 101 / g | 101 / f | 101 / Hits | X / g | X / f | X / Hits | Z / g | Z / f | Z / Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | Single | 108 | 108 | 432 | 8 | 60 | 106 | 47 | 36 | 340 | 56 | 22 | 335 | 57 | 37 | 349 | 58 | 35 | 348 |
| Both | Two cues | 210 | 352 | 1408 | 18 | 180 | 317 | 132 | 126 | 1129 | 163 | 97 | 1142 | 164 | 131 | 1176 | 168 | 132 | 1183 |
| Both | U | 131 | 131 | 524 | 8 | 57 | 147 | 40 | 50 | 397 | 50 | 35 | 392 | 50 | 49 | 409 | 49 | 45 | 401 |
| Both | Eval. | 449 | 591 | 2364 | 34 | 297 | 570 | 219 | 212 | 1866 | 269 | 154 | 1869 | 271 | 217 | 1934 | 275 | 212 | 1932 |
| Rest | Single | 49 | 49 | 196 | 34 | 27 | 61 | 22 | 28 | 132 | 26 | 22 | 128 | 25 | 26 | 132 | 26 | 23 | 130 |
| Rest | Two cues | 84 | 100 | 400 | 32 | 46 | 135 | 34 | 52 | 273 | 39 | 39 | 270 | 42 | 51 | 278 | 42 | 49 | 274 |
| Rest | U | 43 | 43 | 172 | 8 | 21 | 56 | 20 | 24 | 132 | 19 | 15 | 122 | 19 | 25 | 131 | 19 | 24 | 130 |
| Rest | Eval. | 176 | 192 | 768 | 74 | 94 | 252 | 76 | 104 | 537 | 84 | 76 | 520 | 86 | 102 | 541 | 87 | 96 | 534 |
| All | Single | 157 | 157 | 628 | 42 | 87 | 167 | 69 | 64 | 472 | 82 | 44 | 463 | 82 | 63 | 481 | 84 | 58 | 478 |
| All | Two cues | 226 | 452 | 1808 | 50 | 226 | 452 | 166 | 178 | 1402 | 202 | 136 | 1412 | 206 | 182 | 1454 | 210 | 181 | 1457 |
| All | U | 174 | 174 | 696 | 16 | 78 | 203 | 60 | 74 | 529 | 69 | 50 | 514 | 69 | 74 | 540 | 68 | 69 | 531 |
| All | Eval. | 557 | 783 | 3132 | 108 | 391 | 822 | 295 | 316 | 2403 | 353 | 230 | 2389 | 357 | 319 | 2475 | 362 | 308 | 2466 |


## aligned-policy-family

**Exploratory comparisons on 591 cues supported by both passes.** Won and Lost are exclusive correct answers for the first and second rules. Hits covers 2,364 requests, Kept the 297 gains and Shared the 570 shared errors. Below and Through give empirical percentages strictly inside and up to the band of radius $r$. Regrade marks the range with all flagged grades free. Sign requires both checks.

| Contrast | Set | Won | Lost | Net | r | Band | Regrade | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 minus Keep | Hits | 97 | 94 | +3 | 47 | [-44,50] | [-33,42] | 99.34 | 99.45 | – |
| 101 minus Keep | Kept | 55 | 5 | +50 | 28 | [22,78] | [38,63] | 99.40 | 99.55 | + |
| 101 minus Keep | Shared | 14 | 72 | -58 | 28 | [-86,-30] | [-74,-35] | 99.29 | 99.47 | − |
| X minus Keep | Hits | 99 | 31 | +68 | 39 | [29,107] | [27,94] | 99.40 | 99.52 | + |
| X minus Keep | Kept | 59 | 7 | +52 | 28 | [24,80] | [39,61] | 99.36 | 99.52 | + |
| X minus Keep | Shared | 19 | 14 | +5 | 16 | [-11,21] | [-12,21] | 99.27 | 99.57 | – |
| X minus 101 | Hits | 87 | 22 | +65 | 31 | [34,96] | [23,89] | 99.31 | 99.47 | + |
| X minus 101 | Kept | 9 | 7 | +2 | 12 | [-10,14] | [-14,14] | 99.26 | 99.62 | – |
| X minus 101 | Shared | 66 | 3 | +63 | 26 | [37,89] | [41,78] | 99.41 | 99.57 | + |


## hard-photo-counts

**Should the predicted photo get every site?** All rules keep 288 sites. Sites, Pre and Suf give eighths of the budget on the prediction for counts and the two nominal sums. Hard leaves no partner site. Kept and Else split repairs to B by whether O succeeds. Lost counts discarded B hits. Flags count calls with an active tie or cap.

| Rule | Sites | Pre | Suf | Single / Hits | Single / Kept | Single / Else | Single / Lost | Single / Flags | Two cues / Hits | Two cues / Kept | Two cues / Else | Two cues / Lost | Two cues / Flags | U / Hits | U / Kept | U / Else | U / Lost | U / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 4 | 4 | 4 | 374 | 0 | 0 | 0 | 13 | 1,130 | 0 | 0 | 0 | 43 | 415 | 0 | 0 | 0 | 16 |
| 001 | 4 | 4 | 7 | 436 | 57 | 33 | 28 | 6 | 1,342 | 153 | 114 | 55 | 31 | 497 | 53 | 40 | 11 | 21 |
| Keep | 4 | 4 | 8 | 472 | 69 | 64 | 35 | 12 | 1,402 | 166 | 178 | 72 | 27 | 529 | 60 | 74 | 20 | 17 |
| Hard | 8 | 8 | 8 | 481 | 80 | 67 | 40 | 9 | 1,465 | 209 | 186 | 60 | 32 | 550 | 72 | 85 | 22 | 21 |
| 101 | 7 | 4 | 7 | 463 | 82 | 44 | 37 | 4 | 1,412 | 202 | 136 | 56 | 25 | 514 | 69 | 50 | 20 | 19 |
| X | 7 | 4 | 8 | 481 | 82 | 63 | 38 | 8 | 1,454 | 206 | 182 | 64 | 24 | 540 | 69 | 74 | 18 | 9 |
| 111 | 7 | 7 | 7 | 426 | 87 | 0 | 35 | 9 | 1,295 | 226 | 0 | 61 | 25 | 465 | 78 | 0 | 28 | 18 |
| Z | 7 | 7 | 8 | 478 | 84 | 58 | 38 | 10 | 1,457 | 210 | 181 | 64 | 22 | 531 | 68 | 69 | 21 | 11 |

| Rule | Sites | Pre | Suf | Familiar / Hits | Familiar / Kept | Familiar / Else | Familiar / Lost | Familiar / Flags | Eval. / Hits | Eval. / Kept | Eval. / Else | Eval. / Lost | Eval. / Flags | All / Hits | All / Kept | All / Else | All / Lost | All / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 4 | 4 | 4 | 677 | 0 | 0 | 0 | 27 | 1,919 | 0 | 0 | 0 | 72 | 2,596 | 0 | 0 | 0 | 99 |
| 001 | 4 | 4 | 7 | 803 | 98 | 67 | 39 | 17 | 2,275 | 263 | 187 | 94 | 58 | 3,078 | 361 | 254 | 133 | 75 |
| Keep | 4 | 4 | 8 | 841 | 109 | 108 | 53 | 10 | 2,403 | 295 | 316 | 127 | 56 | 3,244 | 404 | 424 | 180 | 66 |
| Hard | 8 | 8 | 8 | 862 | 125 | 100 | 40 | 11 | 2,496 | 361 | 338 | 122 | 62 | 3,358 | 486 | 438 | 162 | 73 |
| 101 | 7 | 4 | 7 | 811 | 124 | 59 | 49 | 19 | 2,389 | 353 | 230 | 113 | 48 | 3,200 | 477 | 289 | 162 | 67 |
| X | 7 | 4 | 8 | 846 | 123 | 94 | 48 | 14 | 2,475 | 357 | 319 | 120 | 41 | 3,321 | 480 | 413 | 168 | 55 |
| 111 | 7 | 7 | 7 | 751 | 131 | 0 | 57 | 16 | 2,186 | 391 | 0 | 124 | 52 | 2,937 | 522 | 0 | 181 | 68 |
| Z | 7 | 7 | 8 | 842 | 124 | 90 | 49 | 15 | 2,466 | 362 | 308 | 123 | 43 | 3,308 | 486 | 398 | 172 | 58 |


## hard-photo-sets

**Requests and forfeited corrections.** Err. counts preview errors and Marked counts requests with any flag. B gets Right correct and misses Gains and Shared. O repairs Gains. The last four columns count gains missed by Hard and Z, with sharp regrading ranges. Eval. excludes Familiar. All includes it.

| Panel | Pairs | Requests | Err. | Marked | Right | Gains | Shared | Hard | Range | Z | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 157 | 628 | 42 | 52 | 374 | 87 | 167 | 7 | [7,12] | 3 | [3,8] |
| Two cues | 226 | 1,808 | 50 | 169 | 1,130 | 226 | 452 | 17 | [12,23] | 16 | [13,24] |
| U | 174 | 696 | 16 | 94 | 415 | 78 | 203 | 6 | [3,18] | 10 | [6,21] |
| Familiar | 136 | 1,088 | 58 | 93 | 677 | 131 | 280 | 6 | [5,12] | 7 | [7,11] |
| Eval. | 557 | 3,132 | 108 | 315 | 1,919 | 391 | 822 | 30 | [22,53] | 29 | [22,53] |
| All | 693 | 4,220 | 166 | 408 | 2,596 | 522 | 1102 | 36 | [27,65] | 36 | [29,64] |


## hard-photo-family

**Five comparisons on evaluation photos.** As in [aligned-policy-family](allocation.md#aligned-policy-family), Won and Lost count exclusive successes for the first and second rules. Regrade allows every flagged grade to change, including those defining Gains. Sign requires agreement of both checks.

| Contrast | Set | Won | Lost | Net | r | Band | Regrade | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| X minus Hard | Hits | 74 | 95 | -21 | 38 | [-59,17] | [-77,26] | 98.84 | 99.05 | – |
| X minus Hard | Kept | 13 | 17 | -4 | 14 | [-18,10] | [-21,13] | 98.61 | 99.16 | – |
| Z minus Hard | Hits | 62 | 92 | -30 | 39 | [-69,9] | [-80,25] | 98.80 | 99.00 | – |
| Z minus Hard | Kept | 16 | 15 | +1 | 15 | [-14,16] | [-13,15] | 98.55 | 99.09 | – |
| Hard minus 111 | Hits | 389 | 79 | +310 | 66 | [244,376] | [251,365] | 98.89 | 99.01 | + |


## hard-page-levels

**All eight rules on original MP-DocVQA questions.** Each reader keeps 384 sites. Use the same eighths as in [hard-photo-counts](allocation.md#hard-photo-counts). All uses 834 records. Uniq. drops both records for each of three repeated inputs and recomputes weights. Kept gives retained gains on the preceding column's full denominator. All values are points out of 100.

| Rule | 7B ANLS / All | 7B ANLS / Kept | 7B ANLS / Uniq. | 7B ANLS / Kept | 7B exact / All | 7B exact / Kept | 7B exact / Uniq. | 7B exact / Kept | Smol ANLS / All | Smol ANLS / Kept | Smol ANLS / Uniq. | Smol ANLS / Kept | Smol exact / All | Smol exact / Kept | Smol exact / Uniq. | Smol exact / Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 60.56 | 0.00 | 60.57 | 0.00 | 44.93 | 0.00 | 44.92 | 0.00 | 30.30 | 0.00 | 30.19 | 0.00 | 0.84 | 0.00 | 0.84 | 0.00 |
| 001 | 60.55 | 2.72 | 60.55 | 2.73 | 44.54 | 2.13 | 44.51 | 2.13 | 28.63 | 3.24 | 28.48 | 3.21 | 1.12 | 0.00 | 1.12 | 0.00 |
| Keep | 58.73 | 3.59 | 58.72 | 3.61 | 42.50 | 2.29 | 42.46 | 2.29 | 26.63 | 3.34 | 26.48 | 3.31 | 0.93 | 0.00 | 0.93 | 0.00 |
| Hard | 77.85 | 17.63 | 77.83 | 17.57 | 66.52 | 19.93 | 66.46 | 19.86 | 45.88 | 17.79 | 45.80 | 17.81 | 1.40 | 0.40 | 1.40 | 0.40 |
| 101 | 73.39 | 16.81 | 73.33 | 16.76 | 60.54 | 19.53 | 60.45 | 19.45 | 44.46 | 17.69 | 44.38 | 17.71 | 1.24 | 0.40 | 1.24 | 0.40 |
| X | 72.39 | 16.72 | 72.33 | 16.66 | 59.71 | 19.30 | 59.62 | 19.23 | 44.00 | 17.45 | 43.93 | 17.47 | 1.11 | 0.40 | 1.11 | 0.40 |
| 111 | 75.39 | 18.22 | 75.32 | 18.16 | 62.12 | 21.02 | 62.02 | 20.94 | 45.23 | 19.33 | 45.14 | 19.35 | 1.47 | 0.74 | 1.47 | 0.74 |
| Z | 74.01 | 17.93 | 73.95 | 17.88 | 61.86 | 20.98 | 61.77 | 20.91 | 44.93 | 18.19 | 44.84 | 18.21 | 1.47 | 0.40 | 1.47 | 0.40 |


## hard-page-flags

**Which responses are uncertain?** Count calls on the 831 distinct inputs. Eight columns select by preview and 18 include both orientations and repeats. First counts initial ties and Tie counts any active tie. Stop counts a stop at the cap length. Either covers a tie or an exhausted cap, with affected inputs, records and groups.

| Reader | Cols. | Calls | First | Tie | Cap | Stop | Either | Inputs | Records | Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 8 | 6648 | 170 | 373 | 8 | 0 | 378 | 206 | 206 | 106 |
| 7B | 18 | 14958 | 446 | 1050 | 13 | 0 | 1059 | 418 | 418 | 153 |
| Smol | 8 | 6648 | 107 | 513 | 43 | 2 | 549 | 323 | 323 | 142 |
| Smol | 18 | 14958 | 238 | 1396 | 104 | 3 | 1478 | 538 | 539 | 164 |


## hard-page-forfeits

**Missed corrections in points.** Gains are O's improvements over B before subtracting losses. The retained amount cannot exceed Gains. Range varies tied or capped grades on ANLS. These comparisons with O are descriptive.

| Reader | Rule | ANLS / Gains | ANLS / Kept | ANLS / Missed | ANLS / Range | Exact match / Gains | Exact match / Kept | Exact match / Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | Hard | 18.22 | 17.63 | 0.59 | [0.37,3.19] | 21.02 | 19.93 | 1.08 |
| 7B | Z | 18.22 | 17.93 | 0.29 | [0.17,3.03] | 21.02 | 20.98 | 0.03 |
| Smol | Hard | 19.33 | 17.79 | 1.53 | [1.20,8.85] | 0.74 | 0.40 | 0.34 |
| Smol | Z | 19.33 | 18.19 | 1.14 | [0.92,8.25] | 0.74 | 0.40 | 0.34 |


## hard-page-family

**Joint tests on two-page questions.** Compare ANLS points for all credit and retained gains. Up and Down are the means of the positive and negative parts of the difference, both reported as magnitudes. SE is the resampling standard deviation. Band uses joint limits and Regrade varies flagged grades separately. Sign requires both ranges to exclude zero on the same side. Differences precede rounding.

| Reader | Set | Contrast | Up | Down | Net | SE | Band | Regrade | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | All | X minus Hard | 1.04 | 6.50 | -5.46 | 0.984 | [-8.53,-2.39] | [-9.66,-0.77] | − |
| 7B | All | Z minus Hard | 1.03 | 4.87 | -3.83 | 0.922 | [-6.70,-0.96] | [-8.37,1.05] | open |
| 7B | All | Hard minus 111 | 4.92 | 2.46 | +2.46 | 1.137 | [-1.09,6.00] | [-1.41,6.94] | open |
| 7B | All | X minus 101 | 0.25 | 1.25 | -1.01 | 0.494 | [-2.54,0.53] | [-4.98,3.70] | open |
| 7B | All | X minus Keep | 15.79 | 2.14 | +13.66 | 1.529 | [8.89,18.42] | [6.91,18.95] | + |
| 7B | All | Z minus 111 | 0.49 | 1.87 | -1.38 | 0.612 | [-3.28,0.53] | [-5.43,3.65] | open |
| 7B | All | X minus Z | 0.79 | 2.41 | -1.63 | 0.601 | [-3.50,0.24] | [-6.37,3.26] | open |
| 7B | Kept | X minus Hard | 0.40 | 1.31 | -0.91 | 0.484 | [-2.42,0.60] | [-2.83,1.34] | open |
| 7B | Kept | Z minus Hard | 0.57 | 0.27 | +0.30 | 0.227 | [-0.40,1.01] | [-1.87,2.05] | open |
| 7B | Kept | X minus 101 | 0.07 | 0.16 | -0.09 | 0.100 | [-0.41,0.22] | [-1.60,1.89] | open |
| 7B | Kept | X minus Keep | 13.31 | 0.18 | +13.13 | 1.277 | [9.15,17.11] | [8.83,15.05] | + |
| 7B | Kept | X minus Z | 0.12 | 1.33 | -1.21 | 0.461 | [-2.65,0.22] | [-2.89,1.13] | open |
| Smol | All | X minus Hard | 3.12 | 4.99 | -1.88 | 1.029 | [-5.08,1.33] | [-8.65,6.87] | open |
| Smol | All | Z minus Hard | 2.42 | 3.37 | -0.95 | 0.783 | [-3.39,1.49] | [-7.20,6.04] | open |
| Smol | All | Hard minus 111 | 3.84 | 3.19 | +0.65 | 0.855 | [-2.01,3.31] | [-8.48,7.95] | open |
| Smol | All | X minus 101 | 1.29 | 1.75 | -0.46 | 0.648 | [-2.48,1.56] | [-7.88,8.96] | open |
| Smol | All | X minus Keep | 19.66 | 2.28 | +17.37 | 1.688 | [12.12,22.63] | [6.93,26.12] | + |
| Smol | All | Z minus 111 | 1.92 | 2.22 | -0.30 | 0.600 | [-2.17,1.57] | [-9.20,7.50] | open |
| Smol | All | X minus Z | 1.51 | 2.44 | -0.93 | 0.680 | [-3.04,1.19] | [-8.20,7.58] | open |
| Smol | Kept | X minus Hard | 0.72 | 1.06 | -0.34 | 0.363 | [-1.47,0.79] | [-2.32,2.94] | open |
| Smol | Kept | Z minus Hard | 0.71 | 0.31 | +0.40 | 0.260 | [-0.41,1.21] | [-1.80,3.75] | open |
| Smol | Kept | X minus 101 | 0.31 | 0.55 | -0.24 | 0.314 | [-1.21,0.74] | [-2.98,2.86] | open |
| Smol | Kept | X minus Keep | 14.17 | 0.06 | +14.11 | 1.350 | [9.91,18.32] | [9.54,17.34] | + |
| Smol | Kept | X minus Z | 0.24 | 0.98 | -0.74 | 0.302 | [-1.68,0.21] | [-3.57,2.18] | open |


## split-weights-counts

**Changing the two suffix multipliers separately.** The predicted image gets $k$ positions and a prefix sum of $u$. The partner gets the respective remainders out of 288. The suffix sums $s_1,s_2$ apply to the prediction and its partner, in that order. Their sum need not be 288. Read the scores as in [hard-photo-counts](allocation.md#hard-photo-counts).

| Panel | Rule | k | u | s<sub>1</sub> | s<sub>2</sub> | Hits | Kept | Else | Lost | Flags | Panel | Hits | Kept | Else | Lost | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 000 | 144 | 144 | 144 | 144 | 374 | 0 | 0 | 0 | 13 | Two cues | 1,130 | 0 | 0 | 0 | 43 |
| Single | Keep | 144 | 144 | 288 | 0 | 472 | 69 | 64 | 35 | 12 | Two cues | 1,402 | 166 | 178 | 72 | 27 |
| Single | Hard | 288 | 288 | 288 | 0 | 481 | 80 | 67 | 40 | 9 | Two cues | 1,465 | 209 | 186 | 60 | 32 |
| Single | 111 | 252 | 252 | 252 | 36 | 426 | 87 | 0 | 35 | 9 | Two cues | 1,295 | 226 | 0 | 61 | 25 |
| Single | 101 | 252 | 144 | 252 | 36 | 463 | 82 | 44 | 37 | 4 | Two cues | 1,412 | 202 | 136 | 56 | 25 |
| Single | Mask | 252 | 144 | 252 | 0 | 478 | 82 | 62 | 40 | 8 | Two cues | 1,454 | 208 | 182 | 66 | 29 |
| Single | Boost | 252 | 144 | 288 | 36 | 466 | 82 | 45 | 35 | 11 | Two cues | 1,419 | 201 | 142 | 54 | 26 |
| Single | X | 252 | 144 | 288 | 0 | 481 | 82 | 63 | 38 | 8 | Two cues | 1,454 | 206 | 182 | 64 | 24 |
| U | 000 | 144 | 144 | 144 | 144 | 415 | 0 | 0 | 0 | 16 | Familiar | 677 | 0 | 0 | 0 | 27 |
| U | Keep | 144 | 144 | 288 | 0 | 529 | 60 | 74 | 20 | 17 | Familiar | 841 | 109 | 108 | 53 | 10 |
| U | Hard | 288 | 288 | 288 | 0 | 550 | 72 | 85 | 22 | 21 | Familiar | 862 | 125 | 100 | 40 | 11 |
| U | 111 | 252 | 252 | 252 | 36 | 465 | 78 | 0 | 28 | 18 | Familiar | 751 | 131 | 0 | 57 | 16 |
| U | 101 | 252 | 144 | 252 | 36 | 514 | 69 | 50 | 20 | 19 | Familiar | 811 | 124 | 59 | 49 | 19 |
| U | Mask | 252 | 144 | 252 | 0 | 541 | 69 | 74 | 17 | 13 | Familiar | 842 | 122 | 92 | 49 | 10 |
| U | Boost | 252 | 144 | 288 | 36 | 522 | 71 | 55 | 19 | 9 | Familiar | 816 | 125 | 64 | 50 | 17 |
| U | X | 252 | 144 | 288 | 0 | 540 | 69 | 74 | 18 | 9 | Familiar | 846 | 123 | 94 | 48 | 14 |
| Eval. | 000 | 144 | 144 | 144 | 144 | 1,919 | 0 | 0 | 0 | 72 | All | 2,596 | 0 | 0 | 0 | 99 |
| Eval. | Keep | 144 | 144 | 288 | 0 | 2,403 | 295 | 316 | 127 | 56 | All | 3,244 | 404 | 424 | 180 | 66 |
| Eval. | Hard | 288 | 288 | 288 | 0 | 2,496 | 361 | 338 | 122 | 62 | All | 3,358 | 486 | 438 | 162 | 73 |
| Eval. | 111 | 252 | 252 | 252 | 36 | 2,186 | 391 | 0 | 124 | 52 | All | 2,937 | 522 | 0 | 181 | 68 |
| Eval. | 101 | 252 | 144 | 252 | 36 | 2,389 | 353 | 230 | 113 | 48 | All | 3,200 | 477 | 289 | 162 | 67 |
| Eval. | Mask | 252 | 144 | 252 | 0 | 2,473 | 359 | 318 | 123 | 50 | All | 3,315 | 481 | 410 | 172 | 60 |
| Eval. | Boost | 252 | 144 | 288 | 36 | 2,407 | 354 | 242 | 108 | 46 | All | 3,223 | 479 | 306 | 158 | 63 |
| Eval. | X | 252 | 144 | 288 | 0 | 2,475 | 357 | 319 | 120 | 41 | All | 3,321 | 480 | 413 | 168 | 55 |


## split-weights-sets

**Support and forfeited corrections.** Use B and O from this batch for Right, Gains and Shared. Err. counts preview errors. Marked counts requests with a flag on any of the eight readings. The last four pairs of columns give corrections forfeited by each of the four rules and the possible counts after regrading.

| Panel | Pairs | n | Err. | Marked | Right | Gains | Shared | 101 | Range | Mask | Range | Boost | Range | X | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 157 | 628 | 42 | 51 | 374 | 87 | 167 | 5 | [4,10] | 5 | [4,11] | 5 | [3,11] | 5 | [3,11] |
| Two cues | 226 | 1,808 | 50 | 157 | 1,130 | 226 | 452 | 24 | [17,34] | 18 | [12,29] | 25 | [16,35] | 20 | [13,31] |
| U | 174 | 696 | 16 | 84 | 415 | 78 | 203 | 9 | [4,20] | 9 | [6,20] | 7 | [4,18] | 9 | [6,19] |
| Familiar | 136 | 1,088 | 58 | 88 | 677 | 131 | 280 | 7 | [6,13] | 9 | [8,13] | 6 | [6,12] | 8 | [7,12] |
| Eval. | 557 | 3,132 | 108 | 292 | 1,919 | 391 | 822 | 38 | [25,64] | 32 | [22,60] | 37 | [23,64] | 34 | [22,61] |
| All | 693 | 4,220 | 166 | 380 | 2,596 | 522 | 1102 | 45 | [31,77] | 41 | [30,73] | 43 | [29,76] | 42 | [29,73] |


## split-weights-family

**Both paths and their interaction on the same 557 pairs.** The five signed columns count eligible requests by their contributions. Hits uses all requests, Kept uses corrections of B by O, and Shared uses errors of both. Net weights the five counts by the corresponding signed values. Regrade also varies eligibility. Below and Through give the empirical percentages strictly inside and through radius $r$.

| Contrast | Set | -2 | -1 | 0 | +1 | +2 | Net | r | Band | Regrade | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mask minus 101 | Hits | 0 | 36 | 2976 | 120 | 0 | +84 | 41 | [43,125] | [28,126] | 99.64 | 99.71 | + |
| Mask minus 101 | Kept | 0 | 6 | 373 | 12 | 0 | +6 | 14 | [-8,20] | [-16,19] | 99.55 | 99.76 | – |
| Mask minus 101 | Shared | 0 | 8 | 718 | 96 | 0 | +88 | 34 | [54,122] | [55,115] | 99.66 | 99.74 | + |
| X minus Boost | Hits | 0 | 38 | 2988 | 106 | 0 | +68 | 39 | [29,107] | [18,105] | 99.60 | 99.69 | + |
| X minus Boost | Kept | 0 | 7 | 374 | 10 | 0 | +3 | 13 | [-10,16] | [-17,20] | 99.55 | 99.77 | – |
| X minus Boost | Shared | 0 | 7 | 731 | 84 | 0 | +77 | 31 | [46,108] | [51,100] | 99.56 | 99.67 | + |
| Boost minus 101 | Hits | 0 | 4 | 3106 | 22 | 0 | +18 | 16 | [2,34] | [-34,60] | 99.67 | 99.81 | – |
| Boost minus 101 | Kept | 0 | 3 | 384 | 4 | 0 | +1 | 8 | [-7,9] | [-20,20] | 99.47 | 99.82 | – |
| Boost minus 101 | Shared | 0 | 1 | 808 | 13 | 0 | +12 | 12 | [0,24] | [-20,35] | 99.55 | 99.77 | – |
| X minus Mask | Hits | 0 | 9 | 3112 | 11 | 0 | +2 | 14 | [-12,16] | [-48,43] | 99.56 | 99.77 | – |
| X minus Mask | Kept | 0 | 4 | 385 | 2 | 0 | -2 | 7 | [-9,5] | [-14,14] | 99.11 | 99.71 | – |
| X minus Mask | Shared | 0 | 3 | 815 | 4 | 0 | +1 | 8 | [-7,9] | [-28,24] | 99.46 | 99.82 | – |
| Interaction | Hits | 0 | 25 | 3098 | 9 | 0 | -16 | 18 | [-34,2] | [-108,77] | 99.55 | 99.73 | – |
| Interaction | Kept | 0 | 5 | 384 | 2 | 0 | -3 | 8 | [-11,5] | [-34,34] | 99.46 | 99.82 | – |
| Interaction | Shared | 0 | 15 | 803 | 4 | 0 | -11 | 14 | [-25,3] | [-63,44] | 99.66 | 99.82 | – |
