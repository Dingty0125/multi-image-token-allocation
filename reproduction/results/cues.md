# Preview hints and removing the selection clause

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Changing the instruction on 136 Familiar pairs.](#hint-command)
- [Sensitivity checks.](#hint-flags)
- [The ten prespecified comparisons.](#hint-tests)
- [Four wordings, one preview on 174 additional pairs.](#hint-levels)
- [Changing the word while holding the allocation fixed.](#hint-shifts)
- [Decomposition on the observed grades.](#hint-turnover)
- [Transitions from N to A.](#hint-flow)
- [Keep the original corrections when changing the prompt.](#transfer-all)
- [Sensitivity on the 84 N gains.](#transfer-limits)
- [Correct answers and contributing pairs, all requests.](#hint-all)
- [Correct answers and contributing pairs on gains.](#hint-gains)
- [Signed differences in correct answers, all requests.](#hint-net-all)
- [Signed differences in recoveries.](#hint-net-gains)
- [Losses under changes to 111.](#hint-losses)
- [Remove the selection clause.](#erasure-levels)
- [Does the ranking persist on the original gains?](#erasure-nets)
- [Two different targets with identical reader text.](#erasure-opposite)

## hint-command

**Changing the instruction on 136 Familiar pairs.** The earlier 7B comparison has 1,088 requests per wording. Each start used nine physical rows. We show Q. The command replaces the selection clause. The bare version drops it. Gains and losses compare B to O within each row. The final three columns count successes and their difference only on those gains.

| User text | All / B | All / M | All / C | All / O | Gains | Losses | On gains / M | On gains / C | On gains / M - C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original clause | 679 | 803 | 593 | 757 | 134 | 56 | 100 | 55 | +45 |
| No clause | 496 | 740 | 410 | 618 | 175 | 53 | 143 | 57 | +86 |
| Ordinal command | 819 | 847 | 808 | 870 | 59 | 8 | 30 | 25 | +5 |


## hint-flags

**Sensitivity checks.** Within each text and layout, the All 18 block counts ties and caps among 12,528 physical readings. The selected eight supply 5,568 calls. First and Tie count top ties on the first step and on any active step, respectively. Cap has no stop in 24 decisions. End stops on step 24. Any is the union of Tie and Cap. Touched gives requests / pairs with at least one selected flag, overall and on gains. The last column varies N and A gain counts on fixed records.

| Layout | ID | All 18 / Tie | All 18 / Cap | Selected eight / First | Selected eight / Tie | Selected eight / Cap | Selected eight / End | Selected eight / Any | Touched / All | Touched / Gains | Gain range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | U | 315 | 0 | 115 | 136 | 0 | 0 | 136 | 103/68 | 21/20 | – |
|  | N | 333 | 0 | 112 | 148 | 0 | 0 | 148 | 108/68 | 20/17 | [76,100] |
|  | A | 302 | 0 | 93 | 122 | 0 | 0 | 122 | 92/63 | 14/12 | [53,72] |
|  | X | 319 | 0 | 109 | 132 | 0 | 0 | 132 | 108/66 | 17/16 | – |
| Exchange | U | 315 | 0 | 115 | 136 | 0 | 0 | 136 | 103/68 | 21/20 | – |
|  | N | 333 | 0 | 112 | 148 | 0 | 0 | 148 | 108/68 | 20/17 | [76,100] |
|  | A | 302 | 0 | 93 | 122 | 0 | 0 | 122 | 92/63 | 14/12 | [53,72] |
|  | X | 319 | 0 | 109 | 132 | 0 | 0 | 132 | 108/66 | 17/16 | – |


## hint-tests

**The ten prespecified comparisons.** Units sum over 696 requests. The final row doubles contributions to account for the two polarity denominators. Estimates, bootstrap SD and simultaneous 95% limits use points. Flag ranges vary the tied or capped grades jointly within each request and text. Sign requires strict agreement of the sampling limits and flag ranges in both layouts. A dash is unresolved.

| Term | Units | Full panel, points / Est. | Full panel, points / SD | Full panel, points / Low | Full panel, points / High | Flag range, units / First | Flag range, units / Exchange | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B change | +65 | 9.34 | 1.56 | 5.06 | 13.62 | [44,86] | [44,86] | + |
| O - B change | -19 | -2.73 | 1.54 | -6.97 | 1.51 | [-54,17] | [-54,17] | – |
| PP, N | -29 | -4.17 | 1.22 | -7.52 | -0.81 | [-42,-19] | [-42,-19] | − |
| QQ, N | +23 | 3.30 | 1.11 | 0.25 | 6.36 | [11,31] | [11,31] | + |
| D<sub>N</sub> | +52 | 7.47 | 1.45 | 3.49 | 11.46 | [35,69] | [35,69] | + |
| PP, A | -26 | -3.74 | 1.13 | -6.84 | -0.63 | [-30,-21] | [-30,-21] | − |
| QQ, A | +11 | 1.58 | 0.89 | -0.86 | 4.02 | [6,13] | [6,13] | – |
| D<sub>A</sub> | +37 | 5.32 | 1.24 | 1.90 | 8.73 | [27,43] | [27,43] | + |
| I | -15 | -2.16 | 1.68 | -6.78 | 2.47 | [-42,8] | [-42,8] | – |
| $I_{without}-I_{with}$ | -10 | -1.44 | 3.29 | -10.46 | 7.59 | [-64,36] | [-64,36] | – |


## hint-levels

**Four wordings, one preview on 174 additional pairs.** Each row includes all 696 requests. B and O count correct answers. Gain and Loss give requests / contributing pairs. PP, QQ, QP and PQ give M minus C on that row's gains. The first letter specifies M's mask and the second C's. $D$ gives QQ minus PP. Signed columns here use counts.

| ID | Field | B | O | O - B | Gain | Loss | PP | QQ | QP | PQ | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U | Original | 415 | 465 | +50 | 78/59 | 28/23 | -28 | +23 | -4 | -1 | +51 |
| N | Unknown | 398 | 453 | +55 | 84/57 | 29/24 | -29 | +23 | -4 | -2 | +52 |
| A | Prediction | 463 | 499 | +36 | 60/38 | 24/19 | -26 | +11 | -10 | -5 | +37 |
| X | Opposite | 332 | 391 | +59 | 90/66 | 31/23 | -28 | +26 | 0 | -2 | +54 |


## hint-shifts

**Changing the word while holding the allocation fixed.** B changes are in correct answers. Half gives $(\mathrm{A}+\mathrm{X})/2-\mathrm{N}$ on B. The interaction $I$ is in units and in points over the row's $n$ requests. Right, wrong and tied refer to the preview. Ties can be right or wrong. Orders reverse the same pair. Six votes requires at least six on both images. Five votes covers the rest. A dash indicates an empty denominator.

| Slice | n | Pairs | B correct / U | B correct / N | B correct / A | B correct / X | B changes / A - N | B changes / A - X | B changes / Half | I / Units | I / Points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 696 | 174 | 415 | 398 | 463 | 332 | +65 | +131 | -0.5 | -15 | -2.16 |
| Right | 680 | 170 | 409 | 392 | 461 | 323 | +69 | +138 | 0.0 | -15 | -2.21 |
| Wrong | 16 | 4 | 6 | 6 | 2 | 9 | -4 | -7 | -0.5 | 0 | 0.00 |
| Tied | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0 | – |
| With | 348 | 174 | 221 | 207 | 235 | 192 | +28 | +43 | 6.5 | -5 | -1.44 |
| Without | 348 | 174 | 194 | 191 | 228 | 140 | +37 | +88 | -7.0 | -10 | -2.87 |
| Order 1 | 348 | 174 | 205 | 201 | 226 | 171 | +25 | +55 | -2.5 | +1 | 0.29 |
| Order 2 | 348 | 174 | 210 | 197 | 237 | 161 | +40 | +76 | 2.0 | -16 | -4.60 |
| Six votes | 608 | 152 | 379 | 366 | 423 | 305 | +57 | +118 | -2.0 | -16 | -2.63 |
| Five votes | 88 | 22 | 36 | 32 | 40 | 27 | +8 | +13 | 1.5 | +1 | 1.14 |


## hint-turnover

**Decomposition on the observed grades.** Size gives requests / pairs. PP, QQ and $D$ are signed counts on the relevant gains, omitted if empty. Departures enter the contribution with a minus sign. The Pairs column counts groups with at least one nonzero contribution. Mean divides signed units by the row size. Points use all 696 requests.

| Set | Size | N / PP | N / QQ | N / D | A / PP | A / QQ | A / D | Contribution to I / Units | Contribution to I / Pairs | Contribution to I / Mean | Contribution to I / Points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained | 42/28 | -20 | +7 | +27 | -14 | +5 | +19 | -8 | 16 | -0.190 | -1.15 |
| Arrivals | 18/12 | – | – | – | -12 | +6 | +18 | +18 | 11 | 1.000 | 2.59 |
| Departures | 42/36 | -9 | +16 | +25 | – | – | – | -25 | 22 | -0.595 | -3.59 |
| Neither | 594/172 | – | – | – | – | – | – | 0 | 0 | 0.000 | 0.00 |


## hint-flow

**Transitions from N to A.** Each two-digit code gives B then O. Rows are neutral, columns name the prediction. The gains have code 01.

| N to A | 00 | 01 | 10 | 11 | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 | 163 | 15 | 13 | 23 | 214 |
| 01 | 4 | 42 | 0 | 38 | 84 |
| 10 | 2 | 0 | 11 | 16 | 29 |
| 11 | 4 | 3 | 0 | 362 | 369 |
| All | 173 | 60 | 24 | 439 | 696 |


## transfer-all

**Keep the original corrections when changing the prompt.** Set fixes gains under one wording. Text selects answers on those requests. U omits the field, N says unknown, A names the prediction and X names its opposite. Err counts preview errors in the set. Columns 000 through 111 give successes. Shift is QQ minus PP. Retain and Depart split the N gains by whether they remain gains at A. Pass and Fail split departures by B at A.

| Set | n | Err | Text | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 | PP | QQ | QP | Shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U | 78 | 1 | U | 0 | 53 | 7 | 29 | 57 | 69 | 30 | 78 | -28 | +23 | -4 | +51 |
|  |  |  | N | 17 | 49 | 4 | 31 | 54 | 68 | 34 | 69 | -23 | +15 | -5 | +38 |
|  |  |  | A | 34 | 57 | 16 | 48 | 64 | 68 | 50 | 70 | -16 | +7 | -7 | +23 |
|  |  |  | X | 10 | 40 | 6 | 20 | 36 | 64 | 30 | 51 | -16 | +10 | +4 | +26 |
| N | 84 | 0 | U | 20 | 61 | 10 | 39 | 61 | 76 | 37 | 72 | -22 | +24 | 0 | +46 |
|  |  |  | N | 0 | 57 | 3 | 32 | 61 | 77 | 34 | 84 | -29 | +23 | -4 | +52 |
|  |  |  | A | 38 | 65 | 19 | 56 | 70 | 77 | 51 | 80 | -14 | +14 | -5 | +28 |
|  |  |  | X | 8 | 50 | 5 | 20 | 42 | 71 | 30 | 54 | -22 | +20 | +8 | +42 |
| A | 60 | 0 | U | 4 | 32 | 4 | 16 | 34 | 52 | 20 | 41 | -18 | +12 | -2 | +30 |
|  |  |  | N | 3 | 28 | 2 | 9 | 33 | 54 | 20 | 45 | -24 | +8 | -5 | +32 |
|  |  |  | A | 0 | 38 | 5 | 22 | 48 | 54 | 27 | 60 | -26 | +11 | -10 | +37 |
|  |  |  | X | 4 | 27 | 2 | 9 | 24 | 51 | 19 | 35 | -15 | +8 | +3 | +23 |
| X | 90 | 0 | U | 42 | 72 | 17 | 56 | 78 | 85 | 51 | 83 | -22 | +21 | -6 | +43 |
|  |  |  | N | 37 | 69 | 12 | 51 | 74 | 84 | 50 | 84 | -23 | +19 | -5 | +42 |
|  |  |  | A | 55 | 74 | 37 | 68 | 80 | 83 | 66 | 86 | -12 | +8 | -6 | +20 |
|  |  |  | X | 0 | 62 | 3 | 34 | 62 | 83 | 36 | 90 | -28 | +26 | 0 | +54 |
| Retain | 42 | 0 | N | 0 | 24 | 1 | 8 | 28 | 39 | 17 | 42 | -20 | +7 | -4 | +27 |
|  |  |  | A | 0 | 26 | 3 | 19 | 33 | 37 | 21 | 42 | -14 | +5 | -7 | +19 |
| Depart | 42 | 0 | N | 0 | 33 | 2 | 24 | 33 | 38 | 17 | 42 | -9 | +16 | 0 | +25 |
|  |  |  | A | 38 | 39 | 16 | 37 | 37 | 40 | 30 | 38 | 0 | +9 | +2 | +9 |
| Pass | 38 | 0 | N | 0 | 33 | 2 | 24 | 30 | 36 | 16 | 38 | -6 | +17 | +3 | +23 |
|  |  |  | A | 38 | 38 | 16 | 37 | 37 | 38 | 29 | 38 | 0 | +9 | +1 | +9 |
| Fail | 4 | 0 | N | 0 | 0 | 0 | 0 | 3 | 2 | 1 | 4 | -3 | -1 | -3 | +2 |
|  |  |  | A | 0 | 1 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 0 | +1 | 0 |


## transfer-limits

**Sensitivity on the 84 N gains.** Fixed varies flagged replies with eligibility frozen. Recount also varies N anchors for the named comparisons. The dash marks an omitted check. Each endpoint is attainable separately. For fixed eligibility, $r$ is the empirical 95% radius per term in counts. Percentages $p_-$ and $p_+$ give strict signs surviving every allowed regrading within each draw (Section E.4).

| Comparison | Net | Fixed | Recount | r | $p_-$ | $p_+$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PP at A | -14 | [-16,-13] | [-20,-9] | 13 | 97.30 | 0.45 |
| QQ at A | +14 | [9,17] | [2,19] | 12 | 0.23 | 91.88 |
| QP at A | -5 | [-8,-3] | [-11,-2] | 10 | 67.63 | 4.22 |
| Shift at A | +28 | [22,33] | [12,38] | 12 | <0.01 | >99.99 |
| $M_{Q}$(A) - B(A) | +27 | [23,31] | [19,32] | 11 | 0 | >99.99 |
| $M_{Q}$(N) - B(A) | +19 | [15,24] | – | 11 | <0.01 | 99.77 |


## hint-all

**Correct answers and contributing pairs, all requests.** Each entry gives a count followed by the number of pairs with at least one such request. Size gives the denominator. Read the three bits as counts, prefix and suffix. U is unchanged, N is neutral, A names the prediction and X names the other image. The favored slot, when present, always follows the original preview. Slice definitions follow [hint-shifts](cues.md#hint-shifts).

| Slice | ID | Size | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | U | 696/174 | 415/155 | 497/157 | 310/142 | 443/157 | 449/153 | 514/156 | 358/147 | 465/157 |
|  | N | 696/174 | 398/149 | 471/155 | 288/137 | 424/155 | 436/150 | 495/156 | 346/142 | 453/154 |
|  | A | 696/174 | 463/153 | 508/156 | 382/148 | 480/155 | 494/153 | 533/154 | 422/148 | 499/153 |
|  | X | 696/174 | 332/141 | 444/153 | 243/123 | 370/149 | 366/146 | 460/154 | 298/128 | 391/148 |
| Right | U | 680/170 | 409/152 | 493/154 | 299/138 | 437/153 | 446/151 | 514/156 | 348/143 | 461/154 |
|  | N | 680/170 | 392/146 | 469/154 | 280/133 | 419/152 | 432/147 | 495/156 | 339/139 | 450/152 |
|  | A | 680/170 | 461/152 | 508/156 | 377/145 | 478/154 | 494/153 | 533/154 | 421/147 | 499/153 |
|  | X | 680/170 | 323/138 | 437/150 | 232/119 | 362/146 | 360/143 | 456/151 | 289/124 | 387/145 |
| Wrong | U | 16/4 | 6/3 | 4/3 | 11/4 | 6/4 | 3/2 | 0/0 | 10/4 | 4/3 |
|  | N | 16/4 | 6/3 | 2/1 | 8/4 | 5/3 | 4/3 | 0/0 | 7/3 | 3/2 |
|  | A | 16/4 | 2/1 | 0/0 | 5/3 | 2/1 | 0/0 | 0/0 | 1/1 | 0/0 |
|  | X | 16/4 | 9/3 | 7/3 | 11/4 | 8/3 | 6/3 | 4/3 | 9/4 | 4/3 |
| Tied | U | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | N | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | A | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | X | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| With | U | 348/174 | 221/122 | 246/132 | 201/114 | 227/122 | 235/127 | 247/130 | 218/121 | 239/128 |
|  | N | 348/174 | 207/116 | 234/128 | 182/108 | 215/117 | 227/121 | 240/124 | 198/113 | 230/120 |
|  | A | 348/174 | 235/125 | 249/132 | 211/118 | 237/125 | 247/132 | 257/132 | 223/122 | 245/129 |
|  | X | 348/174 | 192/112 | 234/127 | 165/100 | 204/114 | 208/114 | 241/128 | 171/101 | 213/118 |
| Without | U | 348/174 | 194/111 | 251/133 | 109/75 | 216/125 | 214/121 | 267/140 | 140/91 | 226/128 |
|  | N | 348/174 | 191/105 | 237/127 | 106/69 | 209/118 | 209/116 | 255/137 | 148/89 | 223/122 |
|  | A | 348/174 | 228/120 | 259/138 | 171/102 | 243/130 | 247/131 | 276/143 | 199/110 | 254/135 |
|  | X | 348/174 | 140/85 | 210/117 | 78/50 | 166/102 | 158/94 | 219/123 | 127/75 | 178/103 |
| Order 1 | U | 348/174 | 205/146 | 245/151 | 158/128 | 217/150 | 223/148 | 258/152 | 180/138 | 232/153 |
|  | N | 348/174 | 201/144 | 235/148 | 149/125 | 208/145 | 214/143 | 249/152 | 173/131 | 225/148 |
|  | A | 348/174 | 226/145 | 252/151 | 185/138 | 233/146 | 244/148 | 267/153 | 206/139 | 249/149 |
|  | X | 348/174 | 171/131 | 226/149 | 126/108 | 181/137 | 183/135 | 234/152 | 149/114 | 195/139 |
| Order 2 | U | 348/174 | 210/148 | 252/154 | 152/125 | 226/152 | 226/145 | 256/153 | 178/132 | 233/149 |
|  | N | 348/174 | 197/143 | 236/150 | 139/115 | 216/150 | 222/146 | 246/150 | 173/128 | 228/148 |
|  | A | 348/174 | 237/150 | 256/153 | 197/140 | 247/154 | 250/149 | 266/152 | 216/141 | 250/151 |
|  | X | 348/174 | 161/127 | 218/149 | 117/101 | 189/140 | 183/130 | 226/147 | 149/115 | 196/138 |
| Six votes | U | 608/152 | 379/139 | 453/141 | 281/126 | 402/141 | 415/138 | 469/140 | 327/131 | 423/140 |
|  | N | 608/152 | 366/134 | 428/138 | 265/123 | 387/139 | 402/136 | 451/140 | 320/129 | 414/138 |
|  | A | 608/152 | 423/139 | 467/142 | 350/132 | 439/140 | 451/138 | 486/139 | 393/134 | 457/138 |
|  | X | 608/152 | 305/127 | 403/137 | 221/111 | 337/134 | 337/132 | 420/138 | 279/117 | 360/133 |
| Five votes | U | 88/22 | 36/16 | 44/16 | 29/16 | 41/16 | 34/15 | 45/16 | 31/16 | 42/17 |
|  | N | 88/22 | 32/15 | 43/17 | 23/14 | 37/16 | 34/14 | 44/16 | 26/13 | 39/16 |
|  | A | 88/22 | 40/14 | 41/14 | 32/16 | 41/15 | 43/15 | 47/15 | 29/14 | 42/15 |
|  | X | 88/22 | 27/14 | 41/16 | 22/12 | 33/15 | 29/14 | 40/16 | 19/11 | 31/15 |


## hint-gains

**Correct answers and contributing pairs on gains.** Each entry gives requests / pairs. The gain set is specific to each wording. Its size is also the number correct under 111. When Size is $0/0$ the counts are zero and all conditional fractions are undefined. See [hint-shifts](cues.md#hint-shifts), [hint-all](cues.md#hint-all) for the slice and wording definitions.

| Slice | ID | Size | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | U | 78/59 | 0/0 | 53/42 | 7/6 | 29/24 | 57/42 | 69/53 | 30/22 | 78/59 |
|  | N | 84/57 | 0/0 | 57/45 | 3/3 | 32/27 | 61/42 | 77/52 | 34/26 | 84/57 |
|  | A | 60/38 | 0/0 | 38/27 | 5/5 | 22/16 | 48/31 | 54/34 | 27/20 | 60/38 |
|  | X | 90/66 | 0/0 | 62/48 | 3/3 | 34/32 | 62/45 | 83/61 | 36/27 | 90/66 |
| Right | U | 77/58 | 0/0 | 53/42 | 6/5 | 28/23 | 57/42 | 69/53 | 29/21 | 77/58 |
|  | N | 84/57 | 0/0 | 57/45 | 3/3 | 32/27 | 61/42 | 77/52 | 34/26 | 84/57 |
|  | A | 60/38 | 0/0 | 38/27 | 5/5 | 22/16 | 48/31 | 54/34 | 27/20 | 60/38 |
|  | X | 90/66 | 0/0 | 62/48 | 3/3 | 34/32 | 62/45 | 83/61 | 36/27 | 90/66 |
| Wrong | U | 1/1 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | 1/1 | 1/1 |
|  | N | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | A | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | X | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| Tied | U | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | N | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | A | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | X | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| With | U | 30/24 | 0/0 | 17/13 | 5/4 | 11/10 | 23/18 | 24/20 | 16/12 | 30/24 |
|  | N | 36/29 | 0/0 | 22/22 | 3/3 | 12/11 | 29/24 | 31/26 | 19/17 | 36/29 |
|  | A | 24/19 | 0/0 | 14/12 | 4/4 | 6/6 | 20/15 | 19/15 | 13/11 | 24/19 |
|  | X | 36/29 | 0/0 | 24/20 | 3/3 | 12/11 | 27/20 | 32/26 | 15/13 | 36/29 |
| Without | U | 48/38 | 0/0 | 36/31 | 2/2 | 18/15 | 34/26 | 45/36 | 14/10 | 48/38 |
|  | N | 48/31 | 0/0 | 35/25 | 0/0 | 20/17 | 32/21 | 46/29 | 15/9 | 48/31 |
|  | A | 36/23 | 0/0 | 24/17 | 1/1 | 16/11 | 28/19 | 35/23 | 14/10 | 36/23 |
|  | X | 54/42 | 0/0 | 38/32 | 0/0 | 22/22 | 35/28 | 51/40 | 21/14 | 54/42 |
| Order 1 | U | 43/42 | 0/0 | 29/29 | 4/4 | 13/12 | 30/29 | 38/37 | 16/16 | 43/42 |
|  | N | 37/35 | 0/0 | 24/24 | 2/2 | 10/10 | 24/23 | 34/32 | 14/14 | 37/35 |
|  | A | 32/29 | 0/0 | 22/20 | 2/2 | 10/10 | 27/25 | 29/26 | 14/13 | 32/29 |
|  | X | 42/40 | 0/0 | 31/30 | 3/3 | 14/14 | 25/24 | 37/35 | 15/15 | 42/40 |
| Order 2 | U | 35/35 | 0/0 | 24/24 | 3/3 | 16/16 | 27/27 | 31/31 | 14/14 | 35/35 |
|  | N | 47/45 | 0/0 | 33/32 | 1/1 | 22/21 | 37/36 | 43/41 | 20/20 | 47/45 |
|  | A | 28/27 | 0/0 | 16/16 | 3/3 | 12/11 | 21/21 | 25/24 | 13/13 | 28/27 |
|  | X | 48/46 | 0/0 | 31/29 | 0/0 | 20/19 | 37/35 | 46/44 | 21/21 | 48/46 |
| Six votes | U | 69/51 | 0/0 | 48/37 | 5/4 | 25/20 | 54/40 | 61/46 | 26/18 | 69/51 |
|  | N | 72/49 | 0/0 | 48/38 | 3/3 | 25/21 | 54/38 | 65/44 | 30/23 | 72/49 |
|  | A | 53/33 | 0/0 | 34/24 | 4/4 | 20/14 | 41/26 | 47/29 | 24/18 | 53/33 |
|  | X | 79/58 | 0/0 | 57/45 | 3/3 | 28/28 | 54/40 | 74/55 | 32/24 | 79/58 |
| Five votes | U | 9/8 | 0/0 | 5/5 | 2/2 | 4/4 | 3/2 | 8/7 | 4/4 | 9/8 |
|  | N | 12/8 | 0/0 | 9/7 | 0/0 | 7/6 | 7/4 | 12/8 | 4/3 | 12/8 |
|  | A | 7/5 | 0/0 | 4/3 | 1/1 | 2/2 | 7/5 | 7/5 | 3/2 | 7/5 |
|  | X | 11/8 | 0/0 | 5/3 | 0/0 | 6/4 | 8/5 | 9/6 | 4/3 | 11/8 |


## hint-net-all

**Signed differences in correct answers, all requests.** Each row gives four comparisons of M to C, three differences between isolated changes, 101 versus 111, and QQ minus PP. Here $k,p,s$ denote 100, 010, 001. The shift in the final column uses all answers. Only the gain-restricted version enters the main interaction. See [hint-shifts](cues.md#hint-shifts), [hint-all](cues.md#hint-all).

| Slice | ID | n | M - C / PP | M - C / QQ | M - C / QP | M - C / PQ | Single differences / k-p | Single differences / s-p | Single differences / k-s | 101 - O | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | U | 696 | -6 | +139 | +48 | +85 | +139 | +187 | -48 | +49 | +145 |
|  | N | 696 | -12 | +125 | +35 | +78 | +148 | +183 | -35 | +42 | +137 |
|  | A | 696 | -14 | +86 | +14 | +58 | +112 | +126 | -14 | +34 | +100 |
|  | X | 696 | +4 | +146 | +78 | +72 | +123 | +201 | -78 | +69 | +142 |
| Right | U | 680 | -9 | +145 | +47 | +89 | +147 | +194 | -47 | +53 | +154 |
|  | N | 680 | -13 | +130 | +37 | +80 | +152 | +189 | -37 | +45 | +143 |
|  | A | 680 | -16 | +87 | +14 | +57 | +117 | +131 | -14 | +34 | +103 |
|  | X | 680 | +2 | +148 | +77 | +73 | +128 | +205 | -77 | +69 | +146 |
| Wrong | U | 16 | +3 | -6 | +1 | -4 | -8 | -7 | -1 | -4 | -9 |
|  | N | 16 | +1 | -5 | -2 | -2 | -4 | -6 | +2 | -3 | -6 |
|  | A | 16 | +2 | -1 | 0 | +1 | -5 | -5 | 0 | 0 | -3 |
|  | X | 16 | +2 | -2 | +1 | -1 | -5 | -4 | -1 | 0 | -4 |
| Tied | U | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | N | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | A | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | X | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| With | U | 348 | -8 | +28 | +11 | +9 | +34 | +45 | -11 | +8 | +36 |
|  | N | 348 | -12 | +36 | +7 | +17 | +45 | +52 | -7 | +10 | +48 |
|  | A | 348 | -10 | +26 | +2 | +14 | +36 | +38 | -2 | +12 | +36 |
|  | X | 348 | -4 | +63 | +26 | +33 | +43 | +69 | -26 | +28 | +67 |
| Without | U | 348 | +2 | +111 | +37 | +76 | +105 | +142 | -37 | +41 | +109 |
|  | N | 348 | 0 | +89 | +28 | +61 | +103 | +131 | -28 | +32 | +89 |
|  | A | 348 | -4 | +60 | +12 | +44 | +76 | +88 | -12 | +22 | +64 |
|  | X | 348 | +8 | +83 | +52 | +39 | +80 | +132 | -52 | +41 | +75 |
| Order 1 | U | 348 | -6 | +65 | +22 | +37 | +65 | +87 | -22 | +26 | +71 |
|  | N | 348 | -6 | +62 | +21 | +35 | +65 | +86 | -21 | +24 | +68 |
|  | A | 348 | -11 | +46 | +8 | +27 | +59 | +67 | -8 | +18 | +57 |
|  | X | 348 | -2 | +77 | +43 | +32 | +57 | +100 | -43 | +39 | +79 |
| Order 2 | U | 348 | 0 | +74 | +26 | +48 | +74 | +100 | -26 | +23 | +74 |
|  | N | 348 | -6 | +63 | +14 | +43 | +83 | +97 | -14 | +18 | +69 |
|  | A | 348 | -3 | +40 | +6 | +31 | +53 | +59 | -6 | +16 | +43 |
|  | X | 348 | +6 | +69 | +35 | +40 | +66 | +101 | -35 | +30 | +63 |
| Six votes | U | 608 | -13 | +126 | +38 | +75 | +134 | +172 | -38 | +46 | +139 |
|  | N | 608 | -15 | +108 | +26 | +67 | +137 | +163 | -26 | +37 | +123 |
|  | A | 608 | -12 | +74 | +16 | +46 | +101 | +117 | -16 | +29 | +86 |
|  | X | 608 | 0 | +124 | +66 | +58 | +116 | +182 | -66 | +60 | +124 |
| Five votes | U | 88 | +7 | +13 | +10 | +10 | +5 | +15 | -10 | +3 | +6 |
|  | N | 88 | +3 | +17 | +9 | +11 | +11 | +20 | -9 | +5 | +14 |
|  | A | 88 | -2 | +12 | -2 | +12 | +11 | +9 | +2 | +5 | +14 |
|  | X | 88 | +4 | +22 | +12 | +14 | +7 | +19 | -12 | +9 | +18 |


## hint-net-gains

**Signed differences in recoveries.** Use only gains under the indicated wording, with $k,p,s$ and the four mask pairs as in [hint-net-all](cues.md#hint-net-all). The last column gives the contribution in units to $D$ within that wording. An empty set has a zero sum and no conditional mean. Slice and wording definitions are in [hint-shifts](cues.md#hint-shifts), [hint-all](cues.md#hint-all).

| Slice | ID | n | M - C / PP | M - C / QQ | M - C / QP | M - C / PQ | Single differences / k-p | Single differences / s-p | Single differences / k-s | 101 - O | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | U | 78 | -28 | +23 | -4 | -1 | +50 | +46 | +4 | -9 | +51 |
|  | N | 84 | -29 | +23 | -4 | -2 | +58 | +54 | +4 | -7 | +52 |
|  | A | 60 | -26 | +11 | -10 | -5 | +43 | +33 | +10 | -6 | +37 |
|  | X | 90 | -28 | +26 | 0 | -2 | +59 | +59 | 0 | -7 | +54 |
| Right | U | 77 | -29 | +24 | -4 | -1 | +51 | +47 | +4 | -8 | +53 |
|  | N | 84 | -29 | +23 | -4 | -2 | +58 | +54 | +4 | -7 | +52 |
|  | A | 60 | -26 | +11 | -10 | -5 | +43 | +33 | +10 | -6 | +37 |
|  | X | 90 | -28 | +26 | 0 | -2 | +59 | +59 | 0 | -7 | +54 |
| Wrong | U | 1 | +1 | -1 | 0 | 0 | -1 | -1 | 0 | -1 | -2 |
|  | N | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | A | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | X | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tied | U | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | N | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | A | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
|  | X | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| With | U | 30 | -12 | +1 | -6 | -5 | +18 | +12 | +6 | -6 | +13 |
|  | N | 36 | -17 | +3 | -7 | -7 | +26 | +19 | +7 | -5 | +20 |
|  | A | 24 | -14 | +1 | -6 | -7 | +16 | +10 | +6 | -5 | +15 |
|  | X | 36 | -15 | +9 | -3 | -3 | +24 | +21 | +3 | -4 | +24 |
| Without | U | 48 | -16 | +22 | +2 | +4 | +32 | +34 | -2 | -3 | +38 |
|  | N | 48 | -12 | +20 | +3 | +5 | +32 | +35 | -3 | -2 | +32 |
|  | A | 36 | -12 | +10 | -4 | +2 | +27 | +23 | +4 | -1 | +22 |
|  | X | 54 | -13 | +17 | +3 | +1 | +35 | +38 | -3 | -3 | +30 |
| Order 1 | U | 43 | -17 | +13 | -1 | -3 | +26 | +25 | +1 | -5 | +30 |
|  | N | 37 | -14 | +10 | 0 | -4 | +22 | +22 | 0 | -3 | +24 |
|  | A | 32 | -17 | +8 | -5 | -4 | +25 | +20 | +5 | -3 | +25 |
|  | X | 42 | -11 | +16 | +6 | -1 | +22 | +28 | -6 | -5 | +27 |
| Order 2 | U | 35 | -11 | +10 | -3 | +2 | +24 | +21 | +3 | -4 | +21 |
|  | N | 47 | -15 | +13 | -4 | +2 | +36 | +32 | +4 | -4 | +28 |
|  | A | 28 | -9 | +3 | -5 | -1 | +18 | +13 | +5 | -3 | +12 |
|  | X | 48 | -17 | +10 | -6 | -1 | +37 | +31 | +6 | -2 | +27 |
| Six votes | U | 69 | -29 | +22 | -6 | -1 | +49 | +43 | +6 | -8 | +51 |
|  | N | 72 | -29 | +18 | -6 | -5 | +51 | +45 | +6 | -7 | +47 |
|  | A | 53 | -21 | +10 | -7 | -4 | +37 | +30 | +7 | -6 | +31 |
|  | X | 79 | -26 | +25 | +3 | -4 | +51 | +54 | -3 | -5 | +51 |
| Five votes | U | 9 | +1 | +1 | +2 | 0 | +1 | +3 | -2 | -1 | 0 |
|  | N | 12 | 0 | +5 | +2 | +3 | +7 | +9 | -2 | 0 | +5 |
|  | A | 7 | -5 | +1 | -3 | -1 | +6 | +3 | +3 | 0 | +6 |
|  | X | 11 | -2 | +1 | -3 | +2 | +8 | +5 | +3 | -2 | +3 |


## hint-losses

**Losses under changes to 111.** Gain and Loss compare 000 to 111. Omitting counts, prefix or suffix from 111 gives 011, 101 or 110. Count requests / pairs on which the omitted reading fails within gains. The last four columns count exclusive successes of 101 and O, on gains and overall. See [hint-shifts](cues.md#hint-shifts), [hint-all](cues.md#hint-all) for slice and wording definitions.

| Slice | ID | Gain | Loss | O succeeds, omission fails on gains / Counts | O succeeds, omission fails on gains / Prefix | O succeeds, omission fails on gains / Suffix | Gains / 101 | Gains / O | All / 101 | All / O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | U | 78/59 | 28/23 | 49/42 | 9/7 | 48/39 | 0 | 9 | 67 | 18 |
|  | N | 84/57 | 29/24 | 52/38 | 7/6 | 50/34 | 0 | 7 | 57 | 15 |
|  | A | 60/38 | 24/19 | 38/27 | 6/5 | 33/23 | 0 | 6 | 40 | 6 |
|  | X | 90/66 | 31/23 | 56/45 | 7/7 | 54/45 | 0 | 7 | 81 | 12 |
| Right | U | 77/58 | 25/21 | 49/42 | 8/6 | 48/39 | 0 | 8 | 67 | 14 |
|  | N | 84/57 | 26/22 | 52/38 | 7/6 | 50/34 | 0 | 7 | 57 | 12 |
|  | A | 60/38 | 22/18 | 38/27 | 6/5 | 33/23 | 0 | 6 | 40 | 6 |
|  | X | 90/66 | 26/21 | 56/45 | 7/7 | 54/45 | 0 | 7 | 81 | 12 |
| Wrong | U | 1/1 | 3/2 | 0/0 | 1/1 | 0/0 | 0 | 1 | 0 | 4 |
|  | N | 0/0 | 3/2 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 3 |
|  | A | 0/0 | 2/1 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
|  | X | 0/0 | 5/2 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
| Tied | U | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
|  | N | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
|  | A | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
|  | X | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 | 0 | 0 |
| With | U | 30/24 | 12/10 | 19/16 | 6/5 | 14/12 | 0 | 6 | 18 | 10 |
|  | N | 36/29 | 13/11 | 24/19 | 5/4 | 17/15 | 0 | 5 | 18 | 8 |
|  | A | 24/19 | 14/11 | 18/13 | 5/4 | 11/10 | 0 | 5 | 17 | 5 |
|  | X | 36/29 | 15/13 | 24/20 | 4/4 | 21/19 | 0 | 4 | 34 | 6 |
| Without | U | 48/38 | 16/13 | 30/26 | 3/2 | 34/29 | 0 | 3 | 49 | 8 |
|  | N | 48/31 | 16/13 | 28/20 | 2/2 | 33/22 | 0 | 2 | 39 | 7 |
|  | A | 36/23 | 10/8 | 20/15 | 1/1 | 22/14 | 0 | 1 | 23 | 1 |
|  | X | 54/42 | 16/13 | 32/27 | 3/3 | 33/28 | 0 | 3 | 47 | 6 |
| Order 1 | U | 43/42 | 16/16 | 30/30 | 5/5 | 27/27 | 0 | 5 | 35 | 9 |
|  | N | 37/35 | 13/13 | 27/26 | 3/3 | 23/22 | 0 | 3 | 32 | 8 |
|  | A | 32/29 | 9/9 | 22/21 | 3/3 | 18/17 | 0 | 3 | 21 | 3 |
|  | X | 42/40 | 18/16 | 28/27 | 5/5 | 27/27 | 0 | 5 | 46 | 7 |
| Order 2 | U | 35/35 | 12/12 | 19/19 | 4/4 | 21/21 | 0 | 4 | 32 | 9 |
|  | N | 47/45 | 16/16 | 25/25 | 4/4 | 27/26 | 0 | 4 | 25 | 7 |
|  | A | 28/27 | 15/15 | 16/16 | 3/3 | 15/15 | 0 | 3 | 19 | 3 |
|  | X | 48/46 | 13/13 | 28/28 | 2/2 | 27/27 | 0 | 2 | 35 | 5 |
| Six votes | U | 69/51 | 25/20 | 44/38 | 8/6 | 43/34 | 0 | 8 | 59 | 13 |
|  | N | 72/49 | 24/19 | 47/35 | 7/6 | 42/28 | 0 | 7 | 48 | 11 |
|  | A | 53/33 | 19/15 | 33/24 | 6/5 | 29/19 | 0 | 6 | 35 | 6 |
|  | X | 79/58 | 24/18 | 51/41 | 5/5 | 47/39 | 0 | 5 | 70 | 10 |
| Five votes | U | 9/8 | 3/3 | 5/4 | 1/1 | 5/5 | 0 | 1 | 8 | 5 |
|  | N | 12/8 | 5/5 | 5/3 | 0/0 | 8/6 | 0 | 0 | 9 | 4 |
|  | A | 7/5 | 5/4 | 5/3 | 0/0 | 4/4 | 0 | 0 | 5 | 0 |
|  | X | 11/8 | 7/5 | 5/4 | 2/2 | 7/6 | 0 | 2 | 11 | 2 |


## erasure-levels

**Remove the selection clause.** Full uses the original prompt. Bare drops the clause from the reader's input. Keep the original preview direction, requested item and gain set. Counts give correct replies. These are the earlier nine-row runs. Photo denotes Familiar. Subscripts give the first weighted query.

| Panel | Text | All requests / n | All requests / B | All requests / M<sub>P</sub> | All requests / M<sub>Q</sub> | All requests / C<sub>P</sub> | All requests / C<sub>Q</sub> | All requests / O | Fixed original gains / n | Fixed original gains / B | Fixed original gains / M<sub>P</sub> | Fixed original gains / M<sub>Q</sub> | Fixed original gains / C<sub>P</sub> | Fixed original gains / C<sub>Q</sub> | Fixed original gains / O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 7B | Full | 1088 | 679 | 704 | 803 | 737 | 593 | 757 | 134 | 0 | 45 | 100 | 107 | 55 | 134 |
|  | Bare | 1088 | 496 | 547 | 740 | 608 | 410 | 618 | 134 | 26 | 39 | 84 | 84 | 42 | 89 |
| Photo 3B | Full | 1088 | 522 | 650 | 722 | 641 | 542 | 729 | 259 | 0 | 142 | 199 | 170 | 123 | 259 |
|  | Bare | 1088 | 490 | 633 | 731 | 641 | 519 | 746 | 259 | 36 | 137 | 184 | 165 | 121 | 240 |
| CORD 7B | Full | 288 | 170 | 190 | 192 | 195 | 175 | 212 | 47 | 0 | 17 | 21 | 30 | 22 | 47 |
|  | Bare | 288 | 128 | 220 | 250 | 205 | 119 | 250 | 47 | 9 | 33 | 36 | 39 | 29 | 44 |
| CORD 3B | Full | 288 | 136 | 190 | 192 | 194 | 156 | 232 | 102 | 0 | 57 | 60 | 81 | 63 | 102 |
|  | Bare | 288 | 120 | 198 | 211 | 212 | 154 | 247 | 102 | 24 | 59 | 67 | 87 | 70 | 99 |


## erasure-nets

**Does the ranking persist on the original gains?** M minus C. Shift gives QQ minus PP. Diff. gives Bare minus Full. Ranges give separately attainable extrema under all allowed changes to marked grades at fixed eligibility. Some intermediate counts are impossible.

| Panel | Text | PP | Range | QQ | Range | QP | Range | Shift | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 7B | Full | -62 | [-68,-52] | +45 | [39,48] | -7 | [-10,0] | +107 | [91,116] |
|  | Bare | -45 | [-48,-45] | +42 | [41,43] | 0 | [-1,0] | +87 | [86,91] |
|  | Diff. | +17 | [4,23] | -3 | [-7,4] | +7 | [-1,10] | -20 | [-30,0] |
| Photo 3B | Full | -28 | [-38,-18] | +76 | [71,81] | +29 | [21,37] | +104 | [89,119] |
|  | Bare | -28 | [-32,-23] | +63 | [55,70] | +19 | [12,24] | +91 | [78,102] |
|  | Diff. | 0 | [-14,15] | -13 | [-26,-1] | -10 | [-25,3] | -13 | [-41,13] |
| CORD 7B | Full | -13 | [-16,-12] | -1 | [-3,0] | -9 | [-11,-8] | +12 | [9,16] |
|  | Bare | -6 | [-6,-6] | +7 | [6,7] | -3 | [-3,-3] | +13 | [12,13] |
|  | Diff. | +7 | [6,10] | +8 | [6,10] | +6 | [5,8] | +1 | [-4,4] |
| CORD 3B | Full | -24 | [-24,-20] | -3 | [-4,0] | -21 | [-22,-18] | +21 | [16,24] |
|  | Bare | -28 | [-30,-28] | -3 | [-3,-1] | -20 | [-20,-18] | +25 | [25,29] |
|  | Diff. | -4 | [-10,-4] | 0 | [-3,3] | +1 | [-2,4] | +4 | [1,13] |


## erasure-opposite

**Two different targets with identical reader text.** Each unit combines both polarities of one cue in one display, using bare answers. Excess is correct replies above the one-answer ceiling. Orders and Pairs count distinct displays and original pairs with at least one double success. Repeat counts pairs where the same cue has double success in both display orders. Ranges apply as in [erasure-nets](cues.md#erasure-nets).

| Panel | Units | Arm | Neither | One | Both | Range | Excess | Range | Orders | Pairs | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 7B | 544 | B | 48 | 496 | 0 | [0,0] | -48 | [-60,-46] | 0 | 0 | 0 |
|  |  | M<sub>P</sub> | 68 | 405 | 71 | [68,82] | +3 | [-7,15] | 36 | 30 | 6 |
|  |  | M<sub>Q</sub> | 57 | 234 | 253 | [251,259] | +196 | [193,205] | 131 | 86 | 45 |
|  |  | C<sub>P</sub> | 63 | 354 | 127 | [125,131] | +64 | [62,73] | 67 | 51 | 16 |
|  |  | C<sub>Q</sub> | 175 | 328 | 41 | [41,45] | -134 | [-138,-116] | 24 | 20 | 4 |
|  |  | O | 63 | 344 | 137 | [133,141] | +74 | [65,82] | 72 | 56 | 16 |
| Photo 3B | 544 | B | 54 | 490 | 0 | [0,0] | -54 | [-64,-52] | 0 | 0 | 0 |
|  |  | M<sub>P</sub> | 61 | 333 | 150 | [148,159] | +89 | [80,103] | 80 | 59 | 21 |
|  |  | M<sub>Q</sub> | 59 | 239 | 246 | [241,256] | +187 | [176,207] | 129 | 73 | 56 |
|  |  | C<sub>P</sub> | 57 | 333 | 154 | [150,163] | +97 | [92,111] | 84 | 54 | 30 |
|  |  | C<sub>Q</sub> | 112 | 345 | 87 | [83,91] | -25 | [-33,-11] | 49 | 34 | 15 |
|  |  | O | 60 | 222 | 262 | [256,264] | +202 | [196,204] | 142 | 83 | 59 |
| CORD 7B | 144 | B | 16 | 128 | 0 | [0,0] | -16 | [-18,-16] | 0 | 0 | 0 |
|  |  | M<sub>P</sub> | 3 | 62 | 79 | [77,79] | +76 | [74,76] | 40 | 26 | 14 |
|  |  | M<sub>Q</sub> | 2 | 34 | 108 | [106,110] | +106 | [104,108] | 55 | 30 | 25 |
|  |  | C<sub>P</sub> | 10 | 63 | 71 | [69,75] | +61 | [57,67] | 36 | 24 | 12 |
|  |  | C<sub>Q</sub> | 45 | 79 | 20 | [20,22] | -25 | [-25,-21] | 10 | 9 | 1 |
|  |  | O | 4 | 30 | 110 | [108,110] | +106 | [104,106] | 56 | 31 | 25 |
| CORD 3B | 144 | B | 24 | 120 | 0 | [0,0] | -24 | [-28,-24] | 0 | 0 | 0 |
|  |  | M<sub>P</sub> | 12 | 66 | 66 | [62,66] | +54 | [46,54] | 34 | 19 | 15 |
|  |  | M<sub>Q</sub> | 5 | 67 | 72 | [72,74] | +67 | [67,69] | 37 | 22 | 15 |
|  |  | C<sub>P</sub> | 14 | 48 | 82 | [82,84] | +68 | [68,70] | 42 | 27 | 15 |
|  |  | C<sub>Q</sub> | 32 | 70 | 42 | [42,42] | +10 | [10,14] | 21 | 14 | 7 |
|  |  | O | 9 | 23 | 112 | [112,112] | +103 | [103,103] | 57 | 31 | 26 |
