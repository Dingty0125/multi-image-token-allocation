# Changing suffix weights with fixed sites

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [How sensitive are the answers to the weight?](#mass-panels)
- [All requests and original gains.](#mass-pool)
- [Choosing a suffix weight on the 136 Familiar pairs.](#mass-calibrate)
- [Eight comparisons on 557 evaluation pairs.](#mass-family)
- [Dropping one calibration pair.](#mass-leave)
- [On the 391 evaluation gains.](#mass-overlap)
- [When can a missed correction be saved?](#mass-direction)
- [Giving marked answers either grade.](#mass-limits)
- [Removing requests with marks.](#mass-delete)
- [Success ranges when marked grades are unknown.](#mass-flag)
- [Paired differences in successes.](#mass-changes)
- [Which original corrections survive a larger menu?](#mass-nested)
- [Which errors of B get corrected?](#error-contrasts)
- [How often do the directions persist?](#error-signs)

## mass-panels

**How sensitive are the answers to the weight?** Count each request once per row. Kept and Miss split the gains of 111 by success or failure. Other counts misses on which both 000 and 111 succeed. Settings $s=144,252$ give 000 and 001. The last three rules use Familiar for calibration (Section E.1).

| Reading | Familiar / Hits | Familiar / Kept | Familiar / Miss | Familiar / Other | Single / Hits | Single / Kept | Single / Miss | Single / Other | Two cues / Hits | Two cues / Kept | Two cues / Miss | Two cues / Other | U / Hits | U / Kept | U / Miss | U / Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s=0 | 257 | 8 | 123 | 439 | 140 | 5 | 82 | 246 | 224 | 7 | 219 | 903 | 69 | 2 | 76 | 335 |
| s=9 | 319 | 5 | 126 | 373 | 170 | 5 | 82 | 213 | 398 | 6 | 220 | 728 | 142 | 2 | 76 | 268 |
| s=18 | 376 | 4 | 127 | 311 | 208 | 5 | 82 | 177 | 522 | 5 | 221 | 605 | 194 | 3 | 75 | 217 |
| s=36 | 457 | 4 | 127 | 230 | 243 | 2 | 85 | 137 | 685 | 4 | 222 | 444 | 251 | 3 | 75 | 160 |
| s=72 | 544 | 6 | 125 | 142 | 300 | 1 | 86 | 79 | 880 | 6 | 220 | 250 | 338 | 3 | 75 | 73 |
| s=144 | 677 | 0 | 131 | 0 | 374 | 0 | 87 | 0 | 1130 | 0 | 226 | 0 | 415 | 0 | 78 | 0 |
| s=216 | 758 | 75 | 56 | 6 | 419 | 41 | 46 | 7 | 1279 | 129 | 97 | 13 | 470 | 36 | 42 | 3 |
| s=252 | 803 | 98 | 33 | 10 | 436 | 57 | 30 | 9 | 1342 | 153 | 73 | 21 | 497 | 53 | 25 | 5 |
| s=270 | 821 | 106 | 25 | 11 | 453 | 65 | 22 | 11 | 1376 | 163 | 63 | 28 | 509 | 60 | 18 | 11 |
| s=279 | 835 | 108 | 23 | 13 | 459 | 67 | 20 | 15 | 1391 | 165 | 61 | 31 | 523 | 61 | 17 | 11 |
| s=288 | 841 | 109 | 22 | 18 | 472 | 69 | 18 | 13 | 1402 | 166 | 60 | 33 | 529 | 60 | 18 | 12 |
| 101 | 811 | 124 | 7 | 11 | 463 | 82 | 5 | 8 | 1412 | 202 | 24 | 12 | 514 | 69 | 9 | 9 |
| 111 | 751 | 131 | 0 | 0 | 426 | 87 | 0 | 0 | 1295 | 226 | 0 | 0 | 465 | 78 | 0 | 0 |
| Any | 941 | 118 | 13 | 0 | 528 | 72 | 15 | 0 | 1522 | 176 | 50 | 0 | 573 | 67 | 11 | 0 |
| Keep | 841 | 109 | 22 | 18 | 472 | 69 | 18 | 13 | 1402 | 166 | 60 | 33 | 529 | 60 | 18 | 12 |
| Total | 841 | 109 | 22 | 18 | 472 | 69 | 18 | 13 | 1402 | 166 | 60 | 33 | 529 | 60 | 18 | 12 |
| Clause | 841 | 109 | 22 | 16 | 466 | 67 | 20 | 14 | 1399 | 165 | 61 | 34 | 525 | 60 | 18 | 11 |


## mass-pool

**All requests and original gains.** Sum the last three panels for evaluation. Pooling all four also includes the calibration data. Lost equals Miss plus Other. New counts successes where 111 fails. Net equals New minus Lost. The two rows 101 and 111 require a prefix specific to the prediction.

| Reading | Evaluation panels / Hits | Evaluation panels / Kept | Evaluation panels / Miss | Evaluation panels / Other | Evaluation panels / Lost | Evaluation panels / New | Evaluation panels / Net | All four panels / Hits | All four panels / Kept | All four panels / Miss | All four panels / Other | All four panels / Lost | All four panels / New | All four panels / Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s=0 | 433 | 14 | 377 | 1484 | 1861 | 108 | -1753 | 690 | 22 | 500 | 1923 | 2423 | 176 | -2247 |
| s=9 | 710 | 13 | 378 | 1209 | 1587 | 111 | -1476 | 1029 | 18 | 504 | 1582 | 2086 | 178 | -1908 |
| s=18 | 924 | 13 | 378 | 999 | 1377 | 115 | -1262 | 1300 | 17 | 505 | 1310 | 1815 | 178 | -1637 |
| s=36 | 1179 | 9 | 382 | 741 | 1123 | 116 | -1007 | 1636 | 13 | 509 | 971 | 1480 | 179 | -1301 |
| s=72 | 1518 | 10 | 381 | 402 | 783 | 115 | -668 | 2062 | 16 | 506 | 544 | 1050 | 175 | -875 |
| s=144 | 1919 | 0 | 391 | 0 | 391 | 124 | -267 | 2596 | 0 | 522 | 0 | 522 | 181 | -341 |
| s=216 | 2168 | 206 | 185 | 23 | 208 | 190 | -18 | 2926 | 281 | 241 | 29 | 270 | 259 | -11 |
| s=252 | 2275 | 263 | 128 | 35 | 163 | 252 | +89 | 3078 | 361 | 161 | 45 | 206 | 347 | +141 |
| s=270 | 2338 | 288 | 103 | 50 | 153 | 305 | +152 | 3159 | 394 | 128 | 61 | 189 | 411 | +222 |
| s=279 | 2373 | 293 | 98 | 57 | 155 | 342 | +187 | 3208 | 401 | 121 | 70 | 191 | 462 | +271 |
| s=288 | 2403 | 295 | 96 | 58 | 154 | 371 | +217 | 3244 | 404 | 118 | 76 | 194 | 501 | +307 |
| 101 | 2389 | 353 | 38 | 29 | 67 | 270 | +203 | 3200 | 477 | 45 | 40 | 85 | 348 | +263 |
| 111 | 2186 | 391 | 0 | 0 | 0 | 0 | 0 | 2937 | 522 | 0 | 0 | 0 | 0 | 0 |
| Any | 2623 | 315 | 76 | 0 | 76 | 513 | +437 | 3564 | 433 | 89 | 0 | 89 | 716 | +627 |
| Keep | 2403 | 295 | 96 | 58 | 154 | 371 | +217 | 3244 | 404 | 118 | 76 | 194 | 501 | +307 |
| Total | 2403 | 295 | 96 | 58 | 154 | 371 | +217 | 3244 | 404 | 118 | 76 | 194 | 501 | +307 |
| Clause | 2390 | 292 | 99 | 59 | 158 | 362 | +204 | 3231 | 401 | 121 | 75 | 196 | 490 | +294 |


## mass-calibrate

**Choosing a suffix weight on the 136 Familiar pairs.** Descending order under each objective. Clause ranks presence and absence separately. The first row fixes the settings used in every panel. Counts refer to the original requests and corrections in each calibration subset.

| Rank | Keep / s | Keep / Kept | Keep / Hits | Total / s | Total / Kept | Total / Hits | Clause, with / s | Clause, with / Kept | Clause, with / Hits | Clause, without / s | Clause, without / Kept | Clause, without / Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 288 | 109 | 841 | 288 | 109 | 841 | 279 | 35 | 420 | 288 | 74 | 421 |
| 2 | 279 | 108 | 835 | 279 | 108 | 835 | 288 | 35 | 420 | 279 | 73 | 415 |
| 3 | 270 | 106 | 821 | 270 | 106 | 821 | 270 | 33 | 413 | 270 | 73 | 408 |
| 4 | 252 | 98 | 803 | 252 | 98 | 803 | 252 | 31 | 410 | 252 | 67 | 393 |
| 5 | 216 | 75 | 758 | 216 | 75 | 758 | 216 | 23 | 390 | 216 | 52 | 368 |
| 6 | 0 | 8 | 257 | 144 | 0 | 677 | 0 | 4 | 156 | 0 | 4 | 101 |
| 7 | 72 | 6 | 544 | 72 | 6 | 544 | 72 | 3 | 330 | 72 | 3 | 214 |
| 8 | 9 | 5 | 319 | 36 | 4 | 457 | 9 | 2 | 200 | 36 | 3 | 168 |
| 9 | 36 | 4 | 457 | 18 | 4 | 376 | 36 | 1 | 289 | 18 | 3 | 132 |
| 10 | 18 | 4 | 376 | 9 | 5 | 319 | 18 | 1 | 244 | 9 | 3 | 119 |
| 11 | 144 | 0 | 677 | 0 | 8 | 257 | 144 | 0 | 374 | 144 | 0 | 303 |


## mass-family

**Eight comparisons on 557 evaluation pairs.** Net counts requests. Flags gives the range allowing marked grades to change on the fixed gain set. Band is Net plus or minus Radius. Below and Through give empirical percentages strictly inside and including the endpoints. Sign requires strict separation from zero in both checks.

| Comparison | Score | Net | Flags | Radius | Band | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Missed by Any | Gains | +76 | [60,77] | 33 | [43,109] | 99.31 | 99.46 | Positive |
| 101 minus Any | Gains | +38 | [17,46] | 32 | [6,70] | 99.31 | 99.46 | Positive |
| Keep minus 001 | All | +128 | [71,185] | 49 | [79,177] | 99.36 | 99.46 | Positive |
| Total minus 001 | All | +128 | [71,185] | 49 | [79,177] | 99.36 | 99.46 | Positive |
| Clause minus 001 | All | +115 | [59,175] | 46 | [69,161] | 99.28 | 99.40 | Positive |
| Keep minus 101 | Gains | -58 | [-66,-46] | 33 | [-91,-25] | 99.32 | 99.46 | Negative |
| Total minus 101 | Gains | -58 | [-66,-46] | 33 | [-91,-25] | 99.32 | 99.46 | Negative |
| Clause minus 101 | Gains | -61 | [-69,-49] | 33 | [-94,-28] | 99.35 | 99.49 | Negative |


## mass-leave

**Dropping one calibration pair.** Count deletions giving each tuple of four settings.

| Keep | Total | With | Without | Pairs |
| --- | ---: | ---: | ---: | ---: |
| 288 | 288 | 279 | 288 | 133 |
| 288 | 288 | 288 | 288 | 3 |


## mass-overlap

**On the 391 evaluation gains.** Win counts successes unique to the row in each comparison. Lose counts the converse.

| Reading | Kept | vs. 001 / Win | vs. 001 / Lose | vs. 101 / Win | vs. 101 / Lose |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any | 315 | 52 | 0 | 18 | 56 |
| Keep | 295 | 42 | 10 | 9 | 67 |
| Total | 295 | 42 | 10 | 9 | 67 |
| Clause | 292 | 40 | 11 | 8 | 69 |


## mass-direction

**When can a missed correction be saved?** Miss counts failures of 001 on original gains. Saved includes any success among the eleven settings. Left counts failures throughout. The first Both counts successes available in both directions. The second requires success at both endpoints and failure at all interior weights.

| Panel | Miss | Saved | Direction / Same | Direction / Both | Direction / Rev. | Strength / Lower | Strength / Higher | Only suppression succeeds / Total | Only suppression succeeds / s=0 | Only suppression succeeds / s=288 | Only suppression succeeds / Both | Left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 33 | 20 | 15 | 0 | 5 | 3 | 12 | 1 | 0 | 1 | 0 | 13 |
| Single | 30 | 15 | 14 | 1 | 1 | 1 | 12 | 3 | 0 | 3 | 0 | 15 |
| Two cues | 73 | 23 | 20 | 1 | 3 | 2 | 16 | 1 | 0 | 1 | 0 | 50 |
| U | 25 | 14 | 12 | 0 | 2 | 0 | 12 | 2 | 0 | 2 | 0 | 11 |
| Eval. | 128 | 52 | 46 | 2 | 6 | 3 | 40 | 6 | 0 | 6 | 0 | 76 |
| All | 161 | 72 | 61 | 2 | 11 | 6 | 52 | 7 | 0 | 7 | 0 | 89 |


## mass-limits

**Giving marked answers either grade.** Err. counts preview errors among requests and gains, respectively. Rows and Calls count requests and distinct selected readings with a flag. Frozen fixes the $g$ gains. Recount allows their membership to change. Net subtracts corrections retained by Any from those retained by 101.

| Panel | Requests and flags / All | Requests and flags / Err. | Requests and flags / Rows | Requests and flags / Calls | Gains / g | Gains / Err. | Gains / Recount | Missed by Any / n | Missed by Any / Frozen | Missed by Any / Recount | 101 minus Any on gains / Net | 101 minus Any on gains / Frozen | 101 minus Any on gains / Recount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 58 | 158 | 227 | 131 | 3 | [123,148] | 13 | [13,16] | [13,19] | +6 | [5,10] | [0,11] |
| Single | 628 | 42 | 103 | 142 | 87 | 0 | [86,99] | 15 | [12,16] | [12,18] | +10 | [7,12] | [4,12] |
| Two cues | 1808 | 50 | 301 | 436 | 226 | 0 | [206,242] | 50 | [39,50] | [37,55] | +26 | [10,30] | [7,36] |
| U | 696 | 16 | 135 | 208 | 78 | 1 | [70,93] | 11 | [9,11] | [8,19] | +2 | [0,4] | [-9,9] |
| Eval. | 3132 | 108 | 539 | 786 | 391 | 1 | [362,434] | 76 | [60,77] | [57,92] | +38 | [17,46] | [2,57] |
| All | 4220 | 166 | 697 | 1013 | 522 | 4 | [485,582] | 89 | [73,93] | [70,111] | +44 | [22,56] | [2,68] |


## mass-delete

**Removing requests with marks.** Drop a request if either anchor (000 or 111) is flagged, then repeat requiring all thirteen grades unmarked. Count surviving pairs and requests. The last five columns concern original gains. Miss counts failures of Any.

| Panel | Check | Pairs | Requests | Gains | 001 | 101 | Any | Miss | 101 minus Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Anchors | 136 | 1046 | 123 | 90 | 116 | 110 | 13 | +6 |
| Familiar | Thirteen | 136 | 930 | 109 | 84 | 105 | 97 | 12 | +8 |
| Single | Anchors | 157 | 607 | 86 | 56 | 81 | 71 | 15 | +10 |
| Single | Thirteen | 157 | 525 | 71 | 48 | 69 | 59 | 12 | +10 |
| Two cues | Anchors | 226 | 1742 | 206 | 138 | 185 | 159 | 47 | +26 |
| Two cues | Thirteen | 226 | 1507 | 175 | 123 | 162 | 141 | 34 | +21 |
| U | Anchors | 174 | 664 | 70 | 49 | 64 | 60 | 10 | +4 |
| U | Thirteen | 171 | 561 | 56 | 41 | 54 | 50 | 6 | +4 |
| Eval. | Anchors | 557 | 3013 | 362 | 243 | 330 | 290 | 72 | +40 |
| Eval. | Thirteen | 554 | 2593 | 302 | 212 | 285 | 250 | 52 | +35 |
| All | Anchors | 693 | 4059 | 485 | 333 | 446 | 400 | 85 | +46 |
| All | Thirteen | 690 | 3523 | 411 | 296 | 390 | 347 | 64 | +43 |


## mass-flag

**Success ranges when marked grades are unknown.** Hits and Kept use all requests and frozen gains respectively. Kept again and Miss again recompute the gain set in every assignment. In particular a success at $s=144$ prevents that request from being a gain in the recount.

| Reading | Evaluation panels / Hits | Evaluation panels / Kept | Evaluation panels / Kept again | Evaluation panels / Miss again | All four panels / Hits | All four panels / Kept | All four panels / Kept again | All four panels / Miss again |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s=0 | [426,482] | [13,26] | [10,28] | [340,419] | [676,753] | [20,34] | [17,40] | [455,558] |
| s=9 | [694,754] | [11,17] | [8,21] | [349,419] | [1010,1084] | [16,22] | [13,30] | [467,559] |
| s=18 | [908,973] | [11,22] | [8,26] | [344,419] | [1280,1361] | [15,26] | [12,34] | [463,560] |
| s=36 | [1160,1229] | [9,16] | [6,24] | [349,421] | [1608,1702] | [13,22] | [10,33] | [466,564] |
| s=72 | [1491,1553] | [7,17] | [5,26] | [351,422] | [2030,2105] | [11,23] | [8,36] | [469,564] |
| s=144 | [1890,1962] | [0,17] | [0,0] | [362,434] | [2556,2655] | [0,24] | [0,0] | [485,582] |
| s=216 | [2146,2209] | [201,210] | [185,231] | [168,217] | [2897,2977] | [274,287] | [251,323] | [222,279] |
| s=252 | [2256,2314] | [259,268] | [240,293] | [114,155] | [3051,3126] | [356,369] | [329,408] | [144,193] |
| s=270 | [2316,2383] | [284,292] | [263,318] | [91,129] | [3132,3216] | [388,400] | [360,440] | [114,160] |
| s=279 | [2355,2413] | [290,299] | [269,323] | [84,124] | [3186,3259] | [398,407] | [370,445] | [106,151] |
| s=288 | [2385,2441] | [294,302] | [273,324] | [81,120] | [3222,3288] | [401,411] | [373,447] | [102,148] |
| 101 | [2377,2425] | [348,360] | [327,390] | [25,64] | [3182,3249] | [471,485] | [442,529] | [31,77] |
| 111 | [2167,2219] | [379,391] | [362,434] | [0,0] | [2914,2982] | [509,522] | [485,582] | [0,0] |
| Any | [2611,2740] | [314,331] | [289,367] | [57,92] | [3546,3714] | [429,449] | [396,502] | [70,111] |
| Keep | [2385,2441] | [294,302] | [273,324] | [81,120] | [3222,3288] | [401,411] | [373,447] | [102,148] |
| Total | [2385,2441] | [294,302] | [273,324] | [81,120] | [3222,3288] | [401,411] | [373,447] | [102,148] |
| Clause | [2373,2431] | [291,299] | [270,320] | [84,123] | [3210,3280] | [398,408] | [370,443] | [105,151] |


## mass-changes

**Paired differences in successes.** Subtract on the same requests before taking bounds. All and Gains give observed totals on all requests and on original corrections. Each Flags column holds these sets fixed. Recount allows the corrections to change. Only the contrasts in [mass-family](suffix.md#mass-family) have simultaneous empirical bands.

| Panel | Comparison | All | Flags | Gains | Flags | Recount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eval. | 101 minus Any | -234 | [-363,-186] | +38 | [17,46] | [2,57] |
| Eval. | 101 minus 001 | +114 | [63,169] | +90 | [80,101] | [73,112] |
| Eval. | Keep minus 001 | +128 | [71,185] | +32 | [26,43] | [19,48] |
| Eval. | Keep minus 101 | +14 | [-40,64] | -58 | [-66,-46] | [-76,-42] |
| Eval. | Total minus 001 | +128 | [71,185] | +32 | [26,43] | [19,48] |
| Eval. | Total minus 101 | +14 | [-40,64] | -58 | [-66,-46] | [-76,-42] |
| Eval. | Clause minus 001 | +115 | [59,175] | +29 | [23,40] | [16,44] |
| Eval. | Clause minus 101 | +1 | [-52,54] | -61 | [-69,-49] | [-79,-46] |
| All | 101 minus Any | -364 | [-532,-297] | +44 | [22,56] | [2,68] |
| All | 101 minus 001 | +122 | [56,198] | +116 | [102,129] | [93,141] |
| All | Keep minus 001 | +166 | [96,237] | +43 | [32,55] | [24,62] |
| All | Keep minus 101 | +44 | [-27,106] | -73 | [-84,-60] | [-95,-53] |
| All | Total minus 001 | +166 | [96,237] | +43 | [32,55] | [24,62] |
| All | Total minus 101 | +44 | [-27,106] | -73 | [-84,-60] | [-95,-53] |
| All | Clause minus 001 | +153 | [84,229] | +40 | [29,52] | [21,58] |
| All | Clause minus 101 | +31 | [-39,98] | -76 | [-87,-63] | [-98,-57] |


## mass-nested

**Which original corrections survive a larger menu?** Both, Fwd., Rev. and None partition gains by success at $s=252$ and $s=36$. Fwd. and Rev. count exclusive successes at the respective settings. Start with 252 and add 36, then 144, then $\{72,216\}$, $\{18,270\}$, $\{9,279\}$ and $\{0,288\}$ in turn. Missed counts failures throughout the available set. The last three columns restrict the menu to $\{216,252,270,279\}$ and give that miss count and its ranges as in [mass-limits](suffix.md#mass-limits).

| Panel | Both directions at 7:1 / Both | Both directions at 7:1 / Fwd. | Both directions at 7:1 / Rev. | Both directions at 7:1 / None | Missed with k available settings / 1 | Missed with k available settings / 2 | Missed with k available settings / 3 | Missed with k available settings / 5 | Missed with k available settings / 7 | Missed with k available settings / 9 | Missed with k available settings / 11 | Interior, s>144 / Miss | Interior, s>144 / Frozen | Interior, s>144 / Recount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1 | 97 | 3 | 30 | 33 | 30 | 30 | 26 | 18 | 14 | 13 | 19 | [19,20] | [19,24] |
| Single | 1 | 56 | 1 | 29 | 30 | 29 | 29 | 28 | 20 | 18 | 15 | 19 | [18,19] | [18,24] |
| Two cues | 3 | 150 | 1 | 72 | 73 | 72 | 72 | 67 | 55 | 51 | 50 | 54 | [49,55] | [45,61] |
| U | 1 | 52 | 2 | 23 | 25 | 23 | 23 | 23 | 15 | 13 | 11 | 15 | [15,15] | [12,25] |
| Eval. | 5 | 258 | 4 | 124 | 128 | 124 | 124 | 118 | 90 | 82 | 76 | 88 | [82,89] | [75,110] |
| All | 6 | 355 | 7 | 154 | 161 | 154 | 154 | 144 | 108 | 96 | 89 | 107 | [101,109] | [94,134] |


## error-contrasts

**Which errors of B get corrected?** Subtract 101 from Keep or Any. On the observed records count successes exclusive to the row (Win) or to 101 (Lose). Kept and Else split errors of B by whether 111 succeeds or fails. Fixed includes both. Recount gives sharp net ranges allowing every marked grade to change and recomputing membership. Eval. excludes Familiar. All includes it.

| Panel | Rule | Kept / Win | Kept / Lose | Kept / Net | Kept / Recount | Else / Win | Else / Lose | Else / Net | Else / Recount | Fixed / Win | Fixed / Lose | Fixed / Net | Fixed / Recount |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Keep | 1 | 16 | -15 | [-19,-11] | 50 | 1 | +49 | [32,55] | 51 | 17 | +34 | [15,41] |
| Familiar | Any | 5 | 11 | -6 | [-11,0] | 88 | 1 | +87 | [70,120] | 93 | 12 | +81 | [60,115] |
| Single | Keep | 1 | 14 | -13 | [-15,-10] | 24 | 4 | +20 | [17,26] | 25 | 18 | +7 | [2,16] |
| Single | Any | 2 | 12 | -10 | [-12,-4] | 41 | 3 | +38 | [31,54] | 43 | 15 | +28 | [20,48] |
| Two cues | Keep | 6 | 42 | -36 | [-47,-26] | 56 | 14 | +42 | [25,53] | 62 | 56 | +6 | [-17,26] |
| Two cues | Any | 10 | 36 | -26 | [-36,-7] | 88 | 8 | +80 | [62,137] | 98 | 44 | +54 | [33,124] |
| U | Keep | 2 | 11 | -9 | [-14,-6] | 28 | 4 | +24 | [10,34] | 30 | 15 | +15 | [-1,26] |
| U | Any | 6 | 8 | -2 | [-9,9] | 44 | 3 | +41 | [27,79] | 50 | 11 | +39 | [23,78] |
| Eval. | Keep | 9 | 67 | -58 | [-76,-42] | 108 | 22 | +86 | [52,113] | 117 | 89 | +28 | [-16,68] |
| Eval. | Any | 18 | 56 | -38 | [-57,-2] | 173 | 14 | +159 | [120,270] | 191 | 70 | +121 | [76,250] |
| All | Keep | 10 | 83 | -73 | [-95,-53] | 158 | 23 | +135 | [84,168] | 168 | 106 | +62 | [-1,109] |
| All | Any | 23 | 67 | -44 | [-68,-2] | 261 | 15 | +246 | [190,390] | 284 | 82 | +202 | [136,365] |


## error-signs

**How often do the directions persist?** Percentages of empirical whole-pair resamples on the evaluation panels. A tie fails. All regradings requires the indicated sign in every allowed assignment within the draw, including any changes to the subset. The last two columns bound the percentage with both of the first two signs, rounding outward.

| Rule | Grades | Strict sign of the net / Kept <0 | Strict sign of the net / Else >0 | Strict sign of the net / Fixed >0 | First two jointly / Lower | First two jointly / Upper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep | Recorded | >99.99 | >99.99 | 92.55 | 99.99 | 100.00 |
| Keep | All regradings | >99.99 | 99.99 | 20.82 | 99.98 | 99.99 |
| Any | Recorded | 99.98 | >99.99 | >99.99 | 99.97 | 99.98 |
| Any | All regradings | 54.57 | >99.99 | 99.98 | 54.56 | 54.57 |
