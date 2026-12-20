# Do receipt switches persist at other starts?

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [What happens to the original switches?](#onset-cohort)
- [Full panel of 1,488 requests.](#onset-panel)
- [Changes on common gains.](#onset-cells)
- [Keeping the same requests across conditions.](#onset-links)
- [How much does onset change the contribution from switches?](#onset-contrasts)
- [Which grades change when weighting starts earlier?](#onset-changes)
- [Which losses preserve all correct grades?](#onset-added)
- [Which direction corrects an error?](#onset-competitors)
- [Excluding successes by competing allocations.](#onset-competitor-counts)
- [Grading the restricted photo gains.](#onset-competitor-votes)

## onset-cohort

**What happens to the original switches?** Set selects the 55 forward switches or all 149 common gains in run I by amount at fixed total, also when grading literally. D uses parsed amounts and L uses strings. On common gains in each row, F and R are forward and reverse switches. The next three columns record missing gains at 96 only, 384 only or both. Pairs and the first Clear refer to F. Two requires only correct C at 96 and M at 384. The second Clear counts requests with no recorded flag in the set. Base counts exact agreement of QR and I on all eight grades within the set under the row's grader. Kept counts how often the indicated run also agrees on these same requests.

| Set | Grade | Run | Common / F | Common / R | Common / Other | Gain missing / Low | Gain missing / High | Gain missing / Both | Forward / Pairs | Forward / Clear | Two | Clear | Same as I / Kept | Same as I / Base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 55 | D | I | 55 | 0 | 0 | 0 | 0 | 0 | 37 | 47 | 55 | 47 | 51 | 51 |
| 55 | D | QR | 51 | 0 | 2 | 0 | 2 | 0 | 34 | 39 | 55 | 41 | 51 | 51 |
| 55 | D | PR | 20 | 0 | 29 | 4 | 2 | 0 | 15 | 16 | 50 | 39 | 20 | 51 |
| 55 | D | QX | 0 | 0 | 0 | 30 | 0 | 25 | 0 | 0 | 9 | 37 | 0 | 51 |
| 55 | D | PX | 0 | 0 | 1 | 29 | 1 | 24 | 0 | 0 | 9 | 35 | 0 | 51 |
| 55 | L | I | 45 | 0 | 2 | 0 | 1 | 7 | 32 | 38 | 46 | 47 | 51 | 51 |
| 55 | L | QR | 42 | 0 | 3 | 0 | 3 | 7 | 30 | 32 | 46 | 41 | 51 | 51 |
| 55 | L | PR | 16 | 0 | 27 | 2 | 3 | 7 | 12 | 13 | 45 | 39 | 21 | 51 |
| 55 | L | QX | 0 | 0 | 0 | 26 | 0 | 29 | 0 | 0 | 6 | 37 | 6 | 51 |
| 55 | L | PX | 0 | 0 | 1 | 25 | 1 | 28 | 0 | 0 | 6 | 35 | 6 | 51 |
| 149 | D | I | 55 | 0 | 94 | 0 | 0 | 0 | 37 | 47 | 116 | 125 | 137 | 137 |
| 149 | D | QR | 54 | 0 | 90 | 1 | 4 | 0 | 35 | 40 | 118 | 101 | 137 | 137 |
| 149 | D | PR | 32 | 0 | 95 | 18 | 3 | 1 | 23 | 22 | 119 | 100 | 61 | 137 |
| 149 | D | QX | 0 | 0 | 0 | 60 | 4 | 85 | 0 | 0 | 37 | 98 | 0 | 137 |
| 149 | D | PX | 0 | 0 | 2 | 58 | 4 | 85 | 0 | 0 | 39 | 96 | 1 | 137 |
| 149 | L | I | 50 | 0 | 81 | 1 | 1 | 16 | 34 | 42 | 94 | 125 | 137 | 137 |
| 149 | L | QR | 50 | 0 | 76 | 2 | 5 | 16 | 34 | 35 | 96 | 101 | 137 | 137 |
| 149 | L | PR | 27 | 0 | 85 | 16 | 4 | 17 | 19 | 18 | 104 | 100 | 58 | 137 |
| 149 | L | QX | 0 | 0 | 1 | 54 | 5 | 89 | 0 | 0 | 24 | 98 | 14 | 137 |
| 149 | L | PX | 0 | 0 | 2 | 53 | 4 | 90 | 0 | 0 | 31 | 96 | 14 | 137 |


## onset-panel

**Full panel of 1,488 requests.** Low uses 96 sites, High 384. Fixed uses $T=384$, Native $T=K$. I is the earlier Q run. Grades as in [onset-cohort](switch-timing.md#onset-cohort). Both counts common gains. Pairs counts distinct pairs for the preceding column. The last six columns give signed units before averaging.

| Total | Grade | Run | Gains / Low | Gains / High | Gains / Both | Gains / Pairs | Forward / F | Forward / Pairs | Reverse / R | Reverse / Pairs | H / Low | H / High | Change / W | Change / S | Change / E | Change / Δ H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | D | I | 487 | 380 | 149 | 78 | 55 | 37 | 0 | 0 | -308 | 140 | 110 | 183 | 265 | 448 |
| Fixed | D | QR | 493 | 378 | 149 | 78 | 55 | 35 | 0 | 0 | -305 | 142 | 110 | 181 | 266 | 447 |
| Fixed | D | PR | 461 | 378 | 144 | 74 | 34 | 24 | 0 | 0 | -360 | 46 | 68 | 151 | 255 | 406 |
| Fixed | D | QX | 57 | 191 | 9 | 8 | 2 | 2 | 0 | 0 | 22 | 150 | 4 | 6 | 122 | 128 |
| Fixed | D | PX | 39 | 191 | 9 | 7 | 2 | 2 | 0 | 0 | -8 | 121 | 4 | 7 | 122 | 129 |
| Fixed | L | I | 463 | 366 | 141 | 75 | 55 | 36 | 0 | 0 | -271 | 145 | 110 | 167 | 249 | 416 |
| Fixed | L | QR | 470 | 360 | 141 | 76 | 55 | 36 | 0 | 0 | -272 | 148 | 110 | 165 | 255 | 420 |
| Fixed | L | PR | 435 | 360 | 137 | 70 | 31 | 22 | 0 | 0 | -331 | 52 | 62 | 142 | 241 | 383 |
| Fixed | L | QX | 64 | 193 | 13 | 10 | 2 | 2 | 0 | 0 | 27 | 154 | 4 | 6 | 121 | 127 |
| Fixed | L | PX | 43 | 193 | 11 | 9 | 2 | 2 | 0 | 0 | -10 | 122 | 4 | 8 | 124 | 132 |
| Native | D | I | 431 | 380 | 127 | 67 | 37 | 27 | 0 | 0 | -234 | 140 | 74 | 135 | 239 | 374 |
| Native | D | QR | 435 | 378 | 126 | 66 | 39 | 28 | 0 | 0 | -248 | 142 | 78 | 139 | 251 | 390 |
| Native | D | PR | 435 | 378 | 126 | 66 | 26 | 20 | 0 | 0 | -297 | 46 | 52 | 128 | 215 | 343 |
| Native | D | QX | 44 | 191 | 5 | 5 | 0 | 0 | 0 | 0 | 20 | 150 | 0 | 3 | 127 | 130 |
| Native | D | PX | 44 | 191 | 5 | 5 | 0 | 0 | 0 | 0 | 13 | 121 | 0 | 0 | 108 | 108 |
| Native | L | I | 415 | 366 | 117 | 63 | 37 | 26 | 0 | 0 | -223 | 145 | 74 | 130 | 238 | 368 |
| Native | L | QR | 418 | 360 | 116 | 63 | 38 | 26 | 0 | 0 | -237 | 148 | 76 | 131 | 254 | 385 |
| Native | L | PR | 418 | 360 | 116 | 63 | 25 | 20 | 0 | 0 | -290 | 52 | 50 | 118 | 224 | 342 |
| Native | L | QX | 46 | 193 | 8 | 7 | 0 | 0 | 0 | 0 | 22 | 154 | 0 | 3 | 129 | 132 |
| Native | L | PX | 46 | 193 | 8 | 7 | 0 | 0 | 0 | 0 | 12 | 122 | 0 | 2 | 108 | 110 |


## onset-cells

**Changes on common gains.** Each central column gives the counts at 384 in the order neither, C only, M only, both. Clear counts unflagged requests, common gains and switches in each direction. Settings as in [onset-panel](switch-timing.md#onset-panel).

| Total | Grade | Run | 96-site state and counts at 384 sites / Neither | 96-site state and counts at 384 sites / C only | 96-site state and counts at 384 sites / M only | 96-site state and counts at 384 sites / Both | Clear / All | Clear / Gains | Clear / F | Clear / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | D | I | 1, 0, 9, 1 | 8, 5, 55, 34 | 1, 0, 2, 0 | 6, 0, 23, 4 | 1286 | 125 | 47 | 0 |
| Fixed | D | QR | 1, 1, 7, 2 | 8, 5, 55, 32 | 0, 0, 2, 0 | 6, 0, 25, 5 | 948 | 99 | 40 | 0 |
| Fixed | D | PR | 0, 2, 3, 4 | 6, 6, 34, 62 | 1, 0, 0, 0 | 3, 1, 16, 6 | 1002 | 98 | 24 | 0 |
| Fixed | D | QX | 2, 0, 1, 0 | 0, 0, 2, 0 | 0, 0, 3, 0 | 0, 0, 1, 0 | 945 | 3 | 0 | 0 |
| Fixed | D | PX | 0, 0, 1, 0 | 0, 1, 2, 1 | 0, 0, 1, 1 | 0, 0, 2, 0 | 944 | 6 | 1 | 0 |
| Fixed | L | I | 3, 1, 11, 4 | 8, 2, 55, 24 | 2, 0, 5, 0 | 6, 0, 17, 3 | 1286 | 119 | 47 | 0 |
| Fixed | L | QR | 4, 1, 9, 5 | 8, 2, 55, 23 | 1, 0, 5, 0 | 6, 0, 17, 5 | 948 | 93 | 37 | 0 |
| Fixed | L | PR | 0, 2, 4, 5 | 8, 6, 31, 55 | 1, 0, 0, 0 | 3, 0, 16, 6 | 1002 | 92 | 21 | 0 |
| Fixed | L | QX | 0, 0, 1, 0 | 0, 0, 2, 0 | 0, 0, 9, 0 | 0, 0, 1, 0 | 945 | 7 | 0 | 0 |
| Fixed | L | PX | 1, 0, 1, 0 | 0, 1, 2, 2 | 0, 0, 1, 1 | 0, 0, 2, 0 | 944 | 5 | 1 | 0 |
| Native | D | I | 2, 0, 12, 8 | 7, 5, 37, 23 | 0, 0, 5, 1 | 3, 0, 20, 4 | 1302 | 105 | 30 | 0 |
| Native | D | QR | 2, 0, 12, 6 | 7, 5, 39, 23 | 0, 0, 4, 1 | 3, 0, 20, 4 | 977 | 93 | 28 | 0 |
| Native | D | PR | 1, 2, 3, 1 | 5, 6, 26, 53 | 0, 0, 2, 2 | 1, 0, 19, 5 | 1005 | 92 | 18 | 0 |
| Native | D | QX | 0, 0, 2, 0 | 0, 0, 0, 0 | 0, 0, 2, 0 | 0, 0, 1, 0 | 944 | 3 | 0 | 0 |
| Native | D | PX | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 3, 1 | 0, 0, 1, 0 | 978 | 4 | 0 | 0 |
| Native | L | I | 4, 0, 14, 7 | 6, 3, 37, 17 | 1, 0, 3, 0 | 2, 0, 20, 3 | 1302 | 99 | 33 | 0 |
| Native | L | QR | 4, 0, 13, 6 | 6, 3, 38, 18 | 1, 0, 3, 0 | 2, 0, 19, 3 | 977 | 85 | 28 | 0 |
| Native | L | PR | 1, 2, 3, 2 | 5, 6, 25, 45 | 0, 0, 0, 1 | 2, 0, 18, 6 | 1005 | 82 | 17 | 0 |
| Native | L | QX | 0, 0, 2, 0 | 0, 0, 0, 0 | 0, 0, 5, 0 | 0, 0, 1, 0 | 944 | 5 | 0 | 0 |
| Native | L | PX | 1, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 3, 0 | 0, 0, 2, 2 | 978 | 4 | 0 | 0 |


## onset-links

**Keeping the same requests across conditions.** Each triple counts requests retained, lost and added going from the first run to the second. Low, High and Both refer to gains, Forward and Reverse to switches. Exact counts identical eight-grade strings across the whole panel. Clear counts requests with no recorded flag in either set of eight calls and the forward and reverse switches retained among them. For native totals, changing onset alone preserves all three gain sets.

| Total | Grade | Runs | Retained, lost, new / Low | Retained, lost, new / High | Retained, lost, new / Both | Retained, lost, new / Forward | Retained, lost, new / Reverse | Exact | Clear / All | Clear / F | Clear / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | D | I→QR | 483, 4, 10 | 369, 11, 9 | 144, 5, 5 | 51, 4, 4 | 0, 0, 0 | 1390 | 890 | 36 | 0 |
| Fixed | D | QR→PR | 392, 101, 69 | 378, 0, 0 | 128, 21, 16 | 21, 34, 13 | 0, 0, 0 | 845 | 748 | 15 | 0 |
| Fixed | D | QX→PX | 15, 42, 24 | 191, 0, 0 | 4, 5, 5 | 0, 2, 2 | 0, 0, 0 | 955 | 724 | 0 | 0 |
| Fixed | D | QR→QX | 26, 467, 31 | 100, 278, 91 | 0, 149, 9 | 0, 55, 2 | 0, 0, 0 | 527 | 659 | 0 | 0 |
| Fixed | D | PR→PX | 24, 437, 15 | 100, 278, 91 | 2, 142, 7 | 0, 34, 2 | 0, 0, 0 | 573 | 703 | 0 | 0 |
| Fixed | L | I→QR | 459, 4, 11 | 353, 13, 7 | 136, 5, 5 | 51, 4, 4 | 0, 0, 0 | 1399 | 890 | 33 | 0 |
| Fixed | L | QR→PR | 370, 100, 65 | 360, 0, 0 | 120, 21, 17 | 17, 38, 14 | 0, 0, 0 | 853 | 748 | 11 | 0 |
| Fixed | L | QX→PX | 15, 49, 28 | 193, 0, 0 | 5, 8, 6 | 0, 2, 2 | 0, 0, 0 | 949 | 724 | 0 | 0 |
| Fixed | L | QR→QX | 32, 438, 32 | 102, 258, 91 | 2, 139, 11 | 0, 55, 2 | 0, 0, 0 | 580 | 659 | 0 | 0 |
| Fixed | L | PR→PX | 26, 409, 17 | 102, 258, 91 | 2, 135, 9 | 0, 31, 2 | 0, 0, 0 | 609 | 703 | 0 | 0 |
| Native | D | I→QR | 428, 3, 7 | 369, 11, 9 | 124, 3, 2 | 34, 3, 5 | 0, 0, 0 | 1395 | 925 | 26 | 0 |
| Native | D | QR→PR | 435, 0, 0 | 378, 0, 0 | 126, 0, 0 | 18, 21, 8 | 0, 0, 0 | 981 | 822 | 12 | 0 |
| Native | D | QX→PX | 44, 0, 0 | 191, 0, 0 | 5, 0, 0 | 0, 0, 0 | 0, 0, 0 | 1013 | 823 | 0 | 0 |
| Native | D | QR→QX | 23, 412, 21 | 100, 278, 91 | 0, 126, 5 | 0, 39, 0 | 0, 0, 0 | 555 | 695 | 0 | 0 |
| Native | D | PR→PX | 23, 412, 21 | 100, 278, 91 | 0, 126, 5 | 0, 26, 0 | 0, 0, 0 | 573 | 751 | 0 | 0 |
| Native | L | I→QR | 413, 2, 5 | 353, 13, 7 | 114, 3, 2 | 33, 4, 5 | 0, 0, 0 | 1398 | 925 | 26 | 0 |
| Native | L | QR→PR | 418, 0, 0 | 360, 0, 0 | 116, 0, 0 | 15, 23, 10 | 0, 0, 0 | 980 | 822 | 9 | 0 |
| Native | L | QX→PX | 46, 0, 0 | 193, 0, 0 | 8, 0, 0 | 0, 0, 0 | 0, 0, 0 | 1024 | 823 | 0 | 0 |
| Native | L | QR→QX | 23, 395, 23 | 102, 258, 91 | 0, 116, 8 | 0, 38, 0 | 0, 0, 0 | 604 | 695 | 0 | 0 |
| Native | L | PR→PX | 23, 395, 23 | 102, 258, 91 | 0, 116, 8 | 0, 25, 0 | 0, 0, 0 | 606 | 751 | 0 | 0 |


## onset-contrasts

**How much does onset change the contribution from switches?** The first three rows per schedule give Q minus P on intact features. The fourth subtracts Q minus P on copied features from the first row. Units are counts before averaging. Points, flag bounds and nominal 95% limits use the full 1,488 requests. Clear requires no flag across the two or four conditions in that contrast. The eight intervals use the default grade.

| Total | Gap | Clear | Default / Units | Default / Points | Default / Flags | Default / 95% limits | Literal / Units | Literal / Points | Literal / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | W | 748 | 42 | 2.82 | [-0.13,4.97] | [0.19,5.46] | 48 | 3.23 | [-0.27,5.24] |
| Fixed | S | 748 | 30 | 2.02 | [-2.55,6.45] | [0.00,4.03] | 23 | 1.55 | [-3.02,5.98] |
| Fixed | Δ H | 748 | 41 | 2.76 | [-9.21,13.37] | [-1.54,7.06] | 37 | 2.49 | [-9.48,12.50] |
| Fixed | $W_R-W_X$ | 465 | 42 | 2.82 | [-0.81,5.78] | [0.10,5.55] | 48 | 3.23 | [-0.94,6.32] |
| Native | W | 822 | 26 | 1.75 | [-0.13,3.49] | [-0.36,3.85] | 26 | 1.75 | [-0.27,3.90] |
| Native | S | 822 | 11 | 0.74 | [-2.02,4.10] | [-0.79,2.26] | 13 | 0.87 | [-1.81,3.97] |
| Native | Δ H | 822 | 47 | 3.16 | [-6.99,11.09] | [-0.06,6.38] | 43 | 2.89 | [-6.65,10.75] |
| Native | $W_R-W_X$ | 560 | 26 | 1.75 | [-0.94,4.03] | [-0.36,3.85] | 26 | 1.75 | [-1.21,4.30] |


## onset-changes

**Which grades change when weighting starts earlier?** The set is all requests or the original switches by amount on that schedule, even for literal grades. Both under Forward counts switches at both starts. $L$ is the number lost. Out loses a gain at one or both widths. Fail keeps both gains but loses a winning control. The remaining losses retain both gains and add correct controls, M at 96, C at 384 or both. Their sum is $A$. The C column alone is $J$. Clear excludes any flag at either start. Bounds free flagged grades at both starts with the original sets fixed.

| Total | Grade | Set | Forward / QR | Forward / Both | Forward / L | Partition of losses / Out | Partition of losses / Fail | Partition of losses / M | Partition of losses / C | Partition of losses / Both | A | Clear / L | Clear / A | Flag bounds / L | Flag bounds / 2A-L | Flag bounds / 2J-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | D | 55 | 51 | 20 | 31 | 4 | 3 | 2 | 21 | 1 | 24 | 18 | 15 | [22,34] | [4,23] | [-2,16] |
| Fixed | D | 1,488 | 55 | 21 | 34 | 4 | 4 | 2 | 23 | 1 | 26 | 18 | 15 | [22,42] | [0,27] | [-7,19] |
| Fixed | L | 55 | 42 | 14 | 28 | 2 | 3 | 3 | 19 | 1 | 23 | 16 | 15 | [20,30] | [7,24] | [-1,15] |
| Fixed | L | 1,488 | 55 | 17 | 38 | 3 | 6 | 3 | 25 | 1 | 29 | 18 | 16 | [23,46] | [1,32] | [-10,21] |
| Native | D | 37 | 34 | 17 | 17 | 0 | 1 | 1 | 15 | 0 | 16 | 14 | 13 | [14,18] | [12,16] | [10,14] |
| Native | D | 1,488 | 39 | 18 | 21 | 0 | 2 | 1 | 17 | 1 | 19 | 15 | 14 | [15,29] | [8,22] | [4,18] |
| Native | L | 37 | 27 | 12 | 15 | 0 | 1 | 1 | 13 | 0 | 14 | 14 | 13 | [14,17] | [12,15] | [10,13] |
| Native | L | 1,488 | 38 | 15 | 23 | 0 | 3 | 1 | 18 | 1 | 20 | 16 | 14 | [18,34] | [8,24] | [-1,19] |


## onset-added

**Which losses preserve all correct grades?** From Q moves weighting earlier. From P moves it later. Both count losses $L$ of the same forward pattern, starting from the indicated onset. $U$ keeps every correct grade, $A$ also keeps both gains and $J$ adds only C at 384. Clear gives $U/L$ excluding flags. Min and Max give attained counts at the extremes of $U/L$, $A/L$ and $J/L$ after freeing flagged grades. Separate extrema can use different assignments. Sets and grades follow [onset-changes](switch-timing.md#onset-changes).

| Total | Grade | Set | From | All successes retained / U/L | All successes retained / Clear | All successes retained / 2U-L | All successes retained / Min | All successes retained / Max | Both gains too / Min | Both gains too / Max | Only C at 384 added / J/L | Only C at 384 added / Min | Only C at 384 added / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | D | 55 | Q | 26/31 | 16/18 | [13,26] | 19/25 | 29/32 | 16/28 | 27/31 | 21/31 | 14/30 | 22/28 |
| Fixed | D | 1,488 | Q | 28/34 | 16/18 | [9,30] | 19/29 | 33/36 | 16/32 | 31/35 | 23/34 | 14/35 | 25/31 |
| Fixed | D | 1,488 | P | 5/13 | 0/6 | [-12,3] | 1/14 | 9/15 | 0/16 | 9/15 | 0/13 | 0/21 | 1/8 |
| Fixed | L | 55 | Q | 24/28 | 15/16 | [14,25] | 18/22 | 27/29 | 16/25 | 26/28 | 19/28 | 13/27 | 20/25 |
| Fixed | L | 1,488 | Q | 30/38 | 16/18 | [8,33] | 20/32 | 36/39 | 18/35 | 35/38 | 25/38 | 14/38 | 27/33 |
| Fixed | L | 1,488 | P | 3/14 | 0/7 | [-15,1] | 1/17 | 8/15 | 0/18 | 8/15 | 0/14 | 0/22 | 2/10 |
| Native | D | 37 | Q | 16/17 | 13/14 | [12,16] | 13/14 | 17/18 | 13/14 | 17/18 | 15/17 | 12/14 | 16/18 |
| Native | D | 1,488 | Q | 19/21 | 14/15 | [8,22] | 14/20 | 23/24 | 14/20 | 23/24 | 17/21 | 13/22 | 20/22 |
| Native | D | 1,488 | P | 4/8 | 2/3 | [-5,7] | 2/9 | 8/9 | 2/9 | 8/9 | 0/8 | 0/12 | 3/6 |
| Native | L | 37 | Q | 14/15 | 13/14 | [12,15] | 13/14 | 16/17 | 13/14 | 16/17 | 13/15 | 12/14 | 15/17 |
| Native | L | 1,488 | Q | 20/23 | 14/16 | [8,24] | 16/24 | 26/28 | 16/24 | 26/28 | 18/23 | 13/27 | 22/25 |
| Native | L | 1,488 | P | 4/10 | 2/5 | [-8,7] | 2/12 | 10/13 | 2/12 | 10/13 | 0/10 | 0/16 | 4/9 |


## onset-competitors

**Which direction corrects an error?** On requests with a failed B, the two bits are success of O and success of the reversed O, in that order. The remaining columns measure recovery on group 10 only. Contributions use all 1,088 photo or 288 test receipt requests as denominator. D and L indicate default and literal grades. The estimates and simultaneous limits are in points.

| Panel | Grade | B fails / 00 | B fails / 01 | B fails / 10 | B fails / 11 | Full prefix P / H | Full prefix P / 95% limits | Question Q / H | Question Q / 95% limits | Q minus P / Diff. | Q minus P / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | 272 | 35 | 251 | 8 | -2.11 | [-6.55,2.32] | 7.08 | [2.04,12.11] | 9.19 | [5.15,13.24] |
| Photo 7 | D,L | 241 | 34 | 124 | 10 | -4.96 | [-7.99,-1.93] | 4.23 | [1.35,7.11] | 9.19 | [5.51,12.87] |
| Test 3 | D | 46 | 4 | 102 | 0 | -8.33 | [-18.88,2.21] | -1.04 | [-10.79,8.70] | 7.29 | [1.81,12.77] |
| Test 3 | L | 71 | 2 | 103 | 0 | -10.76 | [-21.40,-0.13] | -1.04 | [-11.07,8.99] | 9.72 | [2.45,16.99] |
| Test 7 | D | 71 | 0 | 46 | 1 | -4.51 | [-10.85,1.82] | -0.35 | [-6.74,6.05] | 4.17 | [-0.62,8.95] |
| Test 7 | L | 147 | 1 | 43 | 2 | -3.82 | [-9.02,1.38] | -1.74 | [-6.99,3.52] | 2.08 | [-3.82,7.99] |


## onset-competitor-counts

**Excluding successes by competing allocations.** Both and O only partition the gains into groups 11 and 10 in [onset-competitors](switch-timing.md#onset-competitors). Singles also excludes any success of the two reversed single controls. All five additionally excludes successes of either crossed extreme. Miss counts preview errors among the remaining gains. Net gives M minus C successes. Switches gives C alone to M alone and the reverse from P to Q, before and after excluding requests with a flag on any required reading. The final three columns bound the signed counts and their change when flagged grades are free.

| Panel | Grade | Set | Cases / Gains | Cases / Pairs | Cases / Miss | Net / P | Net / Q | Switches / All | Switches / Clear | Freeing flags / P | Freeing flags / Q | Freeing flags / Diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | Both | 8 | 5 | 0 | -5 | -1 | 2/0 | 1/0 | [-8,0] | [-5,1] | [-3,7] |
| Photo 3 | D,L | O only | 251 | 92 | 0 | -23 | 77 | 16/1 | 13/0 | [-37,-9] | [67,89] | [81,122] |
| Photo 3 | D,L | Singles | 190 | 76 | 0 | -24 | 52 | 13/1 | 11/0 | [-38,-11] | [43,63] | [60,95] |
| Photo 3 | D,L | All five | 62 | 33 | 0 | 7 | 35 | 5/0 | 4/0 | [-4,13] | [23,40] | [18,38] |
| Photo 7 | D,L | Both | 10 | 10 | 1 | -8 | -1 | 2/0 | 1/0 | [-11,-5] | [-4,0] | [3,10] |
| Photo 7 | D,L | O only | 124 | 71 | 2 | -54 | 46 | 22/1 | 19/0 | [-64,-41] | [34,54] | [78,116] |
| Photo 7 | D,L | Singles | 72 | 43 | 1 | -39 | 15 | 10/0 | 9/0 | [-41,-32] | [7,20] | [40,60] |
| Photo 7 | D,L | All five | 22 | 15 | 0 | -3 | 12 | 2/0 | 2/0 | [-4,-1] | [4,12] | [6,15] |
| Test 3 | D | Both | 0 | 0 | 0 | 0 | 0 | 0/0 | 0/0 | [-1,0] | [-1,0] | [-1,1] |
| Test 3 | D | O only | 102 | 32 | 0 | -24 | -3 | 2/0 | 1/0 | [-25,-20] | [-6,0] | [15,24] |
| Test 3 | D | Singles | 88 | 29 | 0 | -24 | -6 | 2/0 | 1/0 | [-24,-20] | [-7,-3] | [13,21] |
| Test 3 | D | All five | 38 | 18 | 0 | -7 | 1 | 1/0 | 0/0 | [-8,-2] | [-3,4] | [2,9] |
| Test 3 | L | Both | 0 | 0 | 0 | 0 | 0 | 0/0 | 0/0 | [-1,0] | [-1,0] | [-1,1] |
| Test 3 | L | O only | 103 | 31 | 0 | -31 | -3 | 3/0 | 2/0 | [-31,-26] | [-5,1] | [22,31] |
| Test 3 | L | Singles | 93 | 29 | 0 | -30 | -5 | 3/0 | 2/0 | [-30,-26] | [-7,-2] | [19,28] |
| Test 3 | L | All five | 45 | 21 | 0 | -11 | 0 | 1/0 | 0/0 | [-12,-6] | [-5,3] | [4,12] |
| Test 7 | D | Both | 1 | 1 | 0 | 0 | 0 | 0/0 | 0/0 | [-1,1] | [0,1] | [0,1] |
| Test 7 | D | O only | 46 | 25 | 0 | -13 | -1 | 2/0 | 2/0 | [-19,-10] | [-5,0] | [7,17] |
| Test 7 | D | Singles | 38 | 21 | 0 | -10 | 0 | 0/0 | 0/0 | [-15,-8] | [-4,1] | [6,14] |
| Test 7 | D | All five | 13 | 10 | 0 | -4 | -2 | 0/0 | 0/0 | [-6,-3] | [-3,-1] | [1,4] |
| Test 7 | L | Both | 2 | 2 | 0 | 0 | 0 | 0/0 | 0/0 | [0,2] | [0,1] | [-1,0] |
| Test 7 | L | O only | 43 | 24 | 0 | -11 | -5 | 3/1 | 3/1 | [-15,-11] | [-6,-4] | [6,10] |
| Test 7 | L | Singles | 34 | 21 | 0 | -4 | -3 | 2/1 | 2/1 | [-8,-4] | [-4,-2] | [1,5] |
| Test 7 | L | All five | 27 | 18 | 0 | -1 | -1 | 2/1 | 2/1 | [-4,-1] | [-2,0] | [0,3] |


## onset-competitor-votes

**Grading the restricted photo gains.** Sharp marginal ranges in total credit units over the original 1,088 requests. The three sets are nested as in [onset-competitor-counts](switch-timing.md#onset-competitor-counts). Each rule is nondecreasing in the number of human answers matching the prediction and sends zero to zero and ten to one. Fixed retains flagged grades under that rule. Free permits those grades to vary independently on distinct calls, keeping the three native diagonals shared across starts.

| Panel | Set | Flags | One rule for the panel / Gains | One rule for the panel / P | One rule for the panel / Q | One rule for the panel / Diff. | One rule per request / Gains | One rule per request / P | One rule per request / Q | One rule per request / Diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | O only | Fixed | [113,250] | [-26,-14] | [42,78] | [57,101] | [113,267] | [-60,18] | [8,108] | [49,109] |
| Photo 3 | O only | Free | [110,265] | [-37,-2] | [37,89] | [45,120] | [110,286] | [-70,30] | [3,119] | [32,131] |
| Photo 3 | Singles | Fixed | [82,189] | [-27,-17] | [24,53] | [41,77] | [82,202] | [-56,11] | [-5,78] | [34,84] |
| Photo 3 | Singles | Free | [77,203] | [-38,-8] | [20,63] | [31,93] | [77,222] | [-65,22] | [-10,87] | [18,102] |
| Photo 3 | All five | Fixed | [17,61] | [0,8] | [11,36] | [10,28] | [17,62] | [-8,16] | [5,40] | [9,28] |
| Photo 3 | All five | Free | [12,70] | [-4,14] | [6,40] | [2,36] | [12,76] | [-14,22] | [-1,43] | [-1,37] |
| Photo 7 | O only | Fixed | [65,124] | [-54,-31] | [24,50] | [55,102] | [65,134] | [-65,-24] | [14,62] | [52,113] |
| Photo 7 | O only | Free | [61,134] | [-64,-26] | [19,56] | [47,117] | [61,147] | [-74,-18] | [6,66] | [38,129] |
| Photo 7 | Singles | Fixed | [35,72] | [-39,-20] | [7,20] | [27,56] | [35,79] | [-45,-17] | [-2,27] | [26,61] |
| Photo 7 | Singles | Free | [33,77] | [-41,-19] | [3,23] | [23,62] | [33,88] | [-48,-15] | [-9,29] | [16,69] |
| Photo 7 | All five | Fixed | [11,22] | [-3,-1] | [10,14] | [11,17] | [11,25] | [-4,1] | [9,17] | [11,18] |
| Photo 7 | All five | Free | [8,25] | [-6,0] | [4,14] | [5,19] | [8,34] | [-6,1] | [3,17] | [5,20] |
