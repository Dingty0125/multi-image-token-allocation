# Questions that point to the same target

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Which targets need correction?](#target-criteria)
- [Where do the individual recoveries come from?](#target-versions)
- [Share a prediction.](#target-replay)
- [Allow either prediction for both versions.](#target-ranges)
- [Comparing the two matchings at Q.](#target-crossing)
- [Which signs persist when the photo pairs change?](#target-resampling)

## target-criteria

**Which targets need correction?** O passes both. B fails twice in R, once in E and at least once in J. Pairs and $n$ give contributing photo pairs and eligible matches. A control gets one success if correct twice. PP and QQ subtract C from M at a common start. QP subtracts C at P from M at Q. Free varies every marked grade, including eligibility. Drop gives the fewest complete photo pairs whose removal can eliminate a forced strict QQ sign, first on the recorded grades, then with marks free. Zero means the sign is already open.

| Panel | By | Set | Pairs | n | At P / M | At P / C | At Q / M | At Q / C | Net successes / PP | Net successes / QQ | Net successes / QP | Free grades / PP | Free grades / QQ | Free grades / QP | Drop / Obs. | Drop / Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | W | R | 16 | 20 | 2 | 13 | 15 | 6 | -11 | +9 | +2 | [-13,-10] | [7,9] | [0,3] | 8 | 6 |
|  |  | E | 53 | 66 | 29 | 53 | 52 | 26 | -24 | +26 | -1 | [-32,-17] | [19,34] | [-5,4] | 22 | 15 |
|  |  | J | 63 | 86 | 31 | 66 | 67 | 32 | -35 | +35 | +1 | [-44,-29] | [27,42] | [-4,5] | 28 | 20 |
| Two cues | W | R | 28 | 38 | 6 | 25 | 11 | 15 | -19 | -4 | -14 | [-22,-15] | [-9,-1] | [-18,-11] | 4 | 1 |
|  |  | E | 78 | 104 | 53 | 83 | 95 | 26 | -30 | +69 | +12 | [-40,-23] | [57,79] | [3,22] | 55 | 44 |
|  |  | J | 99 | 142 | 59 | 108 | 106 | 41 | -49 | +65 | -2 | [-57,-44] | [52,72] | [-11,5] | 49 | 37 |
| Familiar | D | R | 19 | 24 | 3 | 19 | 14 | 7 | -16 | +7 | -5 | [-18,-14] | [6,9] | [-5,-3] | 6 | 5 |
|  |  | E | 42 | 52 | 16 | 45 | 50 | 23 | -29 | +27 | +5 | [-36,-18] | [20,34] | [2,9] | 24 | 18 |
|  |  | J | 57 | 76 | 19 | 64 | 64 | 30 | -45 | +34 | 0 | [-52,-34] | [28,41] | [-3,6] | 28 | 23 |
| Single | D | R | 14 | 14 | 0 | 12 | 3 | 3 | -12 | 0 | -9 | [-13,-11] | [-3,2] | [-9,-8] | 0 | 0 |
|  |  | E | 32 | 35 | 17 | 32 | 31 | 12 | -15 | +19 | -1 | [-18,-12] | [17,21] | [-3,0] | 17 | 16 |
|  |  | J | 43 | 49 | 17 | 44 | 34 | 15 | -27 | +19 | -10 | [-31,-23] | [14,23] | [-12,-8] | 17 | 13 |
| Two cues | D | R | 34 | 42 | 5 | 32 | 22 | 10 | -27 | +12 | -10 | [-29,-23] | [7,14] | [-13,-8] | 11 | 6 |
|  |  | E | 71 | 91 | 44 | 77 | 71 | 30 | -33 | +41 | -6 | [-40,-29] | [31,47] | [-12,1] | 35 | 27 |
|  |  | J | 97 | 133 | 49 | 109 | 93 | 40 | -60 | +53 | -16 | [-66,-53] | [40,57] | [-22,-9] | 45 | 34 |


## target-versions

**Where do the individual recoveries come from?** Under W count original requests with B wrong and O right. Both and Only split them by whether the other description also gains. Split Only by the other B,O grades. The last two rows combine individual gains across both prompt types according to B on the other description. Here a control need only pass the current prompt. Other gives the B and O grades on the other prompt. We count contributing photo pairs and individual requests ($n$). Free gives separate extrema with the original chosen directions.

| Prompt | Gains | Familiar / Pairs | Familiar / n | Familiar / PP | Familiar / QQ | Familiar / QP | Familiar / QQ free | Familiar / QP free | Two cues / Pairs | Two cues / n | Two cues / PP | Two cues / QQ | Two cues / QP | Two cues / QQ free | Two cues / QP free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| With | All | 35 | 45 | -28 | +5 | -9 | [0,11] | [-10,-3] | 53 | 69 | -27 | +3 | -16 | [-4,6] | [-21,-15] |
|  | Both | 16 | 20 | -13 | +3 | -3 | [1,3] | [-3,-2] | 28 | 38 | -18 | -9 | -15 | [-13,-6] | [-18,-12] |
|  | Only | 23 | 25 | -15 | +2 | -6 | [-2,9] | [-7,-1] | 28 | 31 | -9 | +12 | -1 | [7,15] | [-6,0] |
|  | Other 00 | 12 | 12 | -7 | +3 | -1 | [0,8] | [-2,1] | 19 | 21 | -6 | +9 | -3 | [5,12] | [-6,-2] |
|  | Other 10 | 1 | 1 | 0 | 0 | 0 | [0,0] | [0,0] | 0 | 0 | 0 | 0 | 0 | [0,1] | [-1,1] |
|  | Other 11 | 11 | 12 | -8 | -1 | -5 | [-2,1] | [-5,-2] | 9 | 10 | -3 | +3 | +2 | [2,3] | [0,2] |
| Without | All | 66 | 86 | -31 | +35 | +1 | [28,43] | [-3,6] | 112 | 157 | -57 | +71 | -6 | [54,82] | [-16,7] |
|  | Both | 16 | 20 | -9 | +9 | +1 | [6,9] | [-1,1] | 28 | 38 | -16 | -3 | -13 | [-8,1] | [-16,-10] |
|  | Only | 55 | 66 | -22 | +26 | 0 | [21,35] | [-3,6] | 92 | 119 | -41 | +74 | +7 | [59,86] | [-1,21] |
|  | Other 00 | 9 | 9 | -2 | +1 | -1 | [1,5] | [-1,1] | 18 | 20 | -11 | +5 | -3 | [1,7] | [-6,0] |
|  | Other 10 | 3 | 3 | -3 | 0 | -1 | [-1,0] | [-1,0] | 4 | 5 | -3 | +3 | 0 | [2,4] | [0,1] |
|  | Other 11 | 46 | 54 | -17 | +25 | +2 | [20,31] | [-1,5] | 71 | 94 | -27 | +66 | +10 | [56,76] | [4,20] |
| Together | Other B right | 56 | 70 | -28 | +24 | -4 | [17,32] | [-7,3] | 82 | 109 | -33 | +72 | +12 | [60,84] | [3,24] |
|  | Other B wrong | 35 | 61 | -31 | +16 | -4 | [9,24] | [-7,1] | 56 | 117 | -51 | +2 | -34 | [-14,12] | [-45,-25] |


## target-replay

**Share a prediction.** The Matches column includes all comparisons. The four prediction columns classify the two original preview decisions, one for a correct choice. For W use presence first. For D use the original display first. The right blocks use one of the two predictions throughout a match and recompute repeated errors, giving count $n$ and three nets on R.

| Panel | By | Matches | Prediction correct / 11 | Prediction correct / 10 | Prediction correct / 01 | Prediction correct / 00 | First prediction for both / n | First prediction for both / PP | First prediction for both / QQ | First prediction for both / QP | Second prediction for both / n | Second prediction for both / PP | Second prediction for both / QQ | Second prediction for both / QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | W | 544 | 494 | 21 | 21 | 8 | 21 | -12 | +9 | +2 | 21 | -12 | +9 | +2 |
| Two cues | W | 904 | 854 | 25 | 25 | 0 | 41 | -20 | -2 | -13 | 45 | -26 | -4 | -16 |
| Familiar | D | 544 | 514 | 1 | 1 | 28 | 24 | -16 | +7 | -5 | 24 | -16 | +7 | -5 |
| Single | D | 314 | 292 | 1 | 1 | 20 | 14 | -12 | 0 | -9 | 14 | -12 | 0 | -9 |
| Two cues | D | 904 | 878 | 1 | 1 | 24 | 42 | -27 | +12 | -10 | 42 | -27 | +12 | -10 |


## target-ranges

**Allow either prediction for both versions.** Consider every common choice from the two previews within each match and vary flagged grades as well. Ranges for $n$, QQ and QP use a separate optimization per entry. Under D the common choice refers to the physical photo, changing slots as necessary.

| Panel | By | Repeated / n | Repeated / QQ | Repeated / QP | Extra / n | Extra / QQ | Extra / QP | Joint / n | Joint / QQ | Joint / QP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | W | [19,24] | [7,10] | [0,3] | [57,78] | [19,38] | [-6,7] | [78,100] | [27,47] | [-5,8] |
| Two cues | W | [33,52] | [-11,3] | [-21,-9] | [94,126] | [55,85] | [1,24] | [132,171] | [48,82] | [-16,9] |
| Familiar | D | [23,27] | [6,9] | [-5,-3] | [46,60] | [20,34] | [2,9] | [72,84] | [28,41] | [-3,6] |
| Single | D | [14,15] | [-3,2] | [-9,-8] | [34,39] | [17,21] | [-3,0] | [48,54] | [14,23] | [-12,-8] |
| Two cues | D | [38,48] | [7,14] | [-13,-8] | [80,100] | [31,47] | [-12,1] | [122,140] | [40,57] | [-22,-9] |


## target-crossing

**Comparing the two matchings at Q.** Each cell under R and J bounds the signed count under D minus the signed count under W. Both use the same four answers per target and reading. Own retains the preview for each request. Display shares a choice within each display. Photo shares one across all four. One counts targets with only one available assignment of choices. First and Last bound the zero as the weight of E increases from zero to one. We give them only when every completion forces a crossing in the same direction. Drop counts photo pairs as in [target-criteria](targets.md#target-criteria) with grades free.

| Panel | Choice | Targets | One | Recorded grades / R | Recorded grades / J | Recorded grades / First | Recorded grades / Last | Free grades / R | Free grades / J | Free grades / First | Free grades / Last | Drop / R | Drop / J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Own | 272 | 272 | [-2,-2] | [-1,-1] | – | – | [-3,2] | [-6,6] | – | – | 0 | 0 |
|  | Display | 272 | 250 | [-2,-2] | [-5,0] | – | – | [-4,2] | [-11,7] | – | – | 0 | 0 |
|  | Photo | 272 | 250 | [-2,-2] | [-5,0] | – | – | [-4,2] | [-11,7] | – | – | 0 | 0 |
| Two cues | Own | 452 | 452 | [16,16] | [-12,-12] | 4/7 | 4/7 | [10,21] | [-24,-4] | 5/16 | 19/23 | 9 | 3 |
|  | Display | 452 | 426 | [11,19] | [-26,-11] | 11/37 | 18/29 | [5,24] | [-36,-2] | 5/39 | 21/23 | 4 | 1 |
|  | Photo | 452 | 426 | [13,18] | [-18,-15] | 13/30 | 17/32 | [7,23] | [-29,-5] | 7/33 | 4/5 | 6 | 4 |


## target-resampling

**Which signs persist when the photo pairs change?** Keep original predictions. For each recorded signed count $s$, $r$ is the least integer radius containing 95% of whole-pair resamples around $s$. Columns $p_-,p_+$ give percentages of resamples where the count stays strictly negative or positive under *every* allowed change to flagged grades. A tie qualifies for neither. D$-$W compares both matchings at QQ using the same four replies. Dashes mark contrasts outside this comparison. All rows are retrospective.

| Panel | By | Set | PP / s | PP / r | PP / $p_-$ | PP / $p_+$ | QQ / s | QQ / r | QQ / $p_-$ | QQ / $p_+$ | QP / s | QP / r | QP / $p_-$ | QP / $p_+$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | W | R | -11 | 8 | 99.17 | 0 | +9 | 7 | 0.31 | 96.21 | +2 | 7 | 17.81 | 46.17 |
|  |  | E | -24 | 13 | 99.62 | <0.01 | +26 | 13 | <0.01 | 99.87 | -1 | 9 | 12.60 | 8.55 |
|  |  | J | -35 | 16 | >99.99 | <0.01 | +35 | 15 | <0.01 | >99.99 | +1 | 11 | 15.96 | 20.59 |
| Two cues | W | R | -19 | 12 | 99.46 | <0.01 | -4 | 8 | 54.79 | 1.04 | -14 | 12 | 97.00 | 0.02 |
|  |  | E | -30 | 15 | 99.87 | <0.01 | +69 | 18 | <0.01 | >99.99 | +12 | 9 | <0.01 | 70.20 |
|  |  | J | -49 | 19 | >99.99 | <0.01 | +65 | 20 | <0.01 | >99.99 | -2 | 15 | 24.88 | 6.74 |
| Familiar | D | R | -16 | 10 | 99.90 | <0.01 | +7 | 7 | 0.31 | 93.82 | -5 | 8 | 73.57 | 9.54 |
|  |  | E | -29 | 11 | 99.96 | 0 | +27 | 11 | <0.01 | >99.99 | +5 | 6 | 0.09 | 67.42 |
|  |  | J | -45 | 15 | >99.99 | <0.01 | +34 | 13 | <0.01 | >99.99 | 0 | 11 | 10.78 | 25.85 |
| Single | D | R | -12 | 6 | >99.99 | 0 | 0 | 4 | 14.80 | 4.70 | -9 | 6 | 99.60 | 0.05 |
|  |  | E | -15 | 8 | 99.93 | <0.01 | +19 | 10 | <0.01 | 99.99 | -1 | 5 | 42.85 | 11.70 |
|  |  | J | -27 | 10 | >99.99 | <0.01 | +19 | 10 | <0.01 | 99.52 | -10 | 8 | 96.56 | 0.15 |
| Two cues | D | R | -27 | 12 | >99.99 | <0.01 | +12 | 9 | 0.12 | 90.62 | -10 | 9 | 93.79 | 0.16 |
|  |  | E | -33 | 15 | >99.99 | <0.01 | +41 | 16 | <0.01 | >99.99 | -6 | 11 | 39.10 | 0.84 |
|  |  | J | -60 | 19 | >99.99 | <0.01 | +53 | 18 | <0.01 | >99.99 | -16 | 15 | 87.20 | 0.05 |
| Familiar | D-W | R | – | – | – | – | -2 | 7 | 23.36 | 16.34 | – | – | – | – |
|  |  | E | – | – | – | – | +1 | 13 | 11.19 | 12.43 | – | – | – | – |
|  |  | J | – | – | – | – | -1 | 10 | 8.86 | 8.02 | – | – | – | – |
| Two cues | D-W | R | – | – | – | – | +16 | 11 | <0.01 | 96.76 | – | – | – | – |
|  |  | E | – | – | – | – | -28 | 18 | 97.57 | <0.01 | – | – | – | – |
|  |  | J | – | – | – | – | -12 | 13 | 69.37 | 0.02 | – | – | – | – |
