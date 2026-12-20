# When weights enter the reader

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Same gains, different control rankings.](#onset-native)
- [Where did the gains move?](#onset-matrix)
- [How many switches are sensitive to flags?](#onset-native-flags)
- [Requiring both display orders.](#onset-displays)
- [Which human answers count?](#onset-votes)
- [Varying every increment in credit.](#onset-vote-limits)
- [How much uniformity does the reversal require?](#onset-rules)
- [Same features, opposite control rankings.](#onset-order)
- [Twenty distinct scalars from constant image features.](#onset-exact)
- [How much movement is visible without the links?](#movement-total)
- [How much comes from groups with several gains?](#movement-groups)

## onset-native

**Same gains, different control rankings.** Each reader uses its own preview at $K=T=288$. Gains records how many requests improve. Moved counts those gains with a change in either control grade. We report the signed recovery contribution $H$ in points over all 1,088 photo or 288 test receipt requests. D and L denote default and literal grades. The photo grades coincide. Limits are nominally simultaneous over 24 terms.

| Panel | Grade | Gains | Moved | Full prefix P / H | Full prefix P / 95% limits | Question Q / H | Question Q / 95% limits | Q minus P / Diff. | Q minus P / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | 259 | 103 | -2.57 | [-7.01,1.87] | 6.99 | [2.00,11.97] | 9.56 | [5.43,13.69] |
| Photo 7 | D,L | 134 | 90 | -5.70 | [-8.84,-2.56] | 4.14 | [1.19,7.08] | 9.83 | [6.12,13.55] |
| Test 3 | D | 102 | 28 | -8.33 | [-18.91,2.24] | -1.04 | [-10.81,8.73] | 7.29 | [1.77,12.82] |
| Test 3 | L | 103 | 36 | -10.76 | [-21.42,-0.11] | -1.04 | [-11.11,9.03] | 9.72 | [2.46,16.98] |
| Test 7 | D | 47 | 24 | -4.51 | [-10.85,1.82] | -0.35 | [-6.76,6.07] | 4.17 | [-0.65,8.98] |
| Test 7 | L | 45 | 26 | -3.82 | [-9.02,1.38] | -1.74 | [-7.00,3.53] | 2.08 | [-3.82,7.99] |


## onset-matrix

**Where did the gains move?** Each starting cell contains the four destination counts under Q in the order neither, C alone, M alone, both. For instance, the 73 Photo 7 gains recovered by C alone under P divide into 6, 18, 24 and 25. Signed counts give M minus C successes on all gains and their difference. Rest gives the change on requests outside the gain set.

| Panel | Grade | Starting cell under P / Neither | Starting cell under P / C only | Starting cell under P / M only | Starting cell under P / Both | Signed counts / P | Signed counts / Q | Signed counts / Diff. | Signed counts / Rest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | 12,3,23,0 | 2,39,18,20 | 1,1,48,1 | 0,2,32,57 | -28 | 76 | 104 | 67 |
| Photo 7 | D,L | 7,0,9,0 | 6,18,24,25 | 1,1,9,0 | 0,1,23,10 | -62 | 45 | 107 | 136 |
| Test 3 | D | 12,0,2,0 | 6,20,2,3 | 0,0,6,1 | 1,3,10,36 | -24 | -3 | 21 | 19 |
| Test 3 | L | 13,0,2,0 | 7,22,3,5 | 1,0,4,1 | 1,3,13,28 | -31 | -3 | 28 | 23 |
| Test 7 | D | 5,2,3,0 | 7,9,2,2 | 0,0,5,2 | 0,3,3,4 | -13 | -1 | 12 | 10 |
| Test 7 | L | 6,2,3,0 | 6,7,3,2 | 2,1,2,2 | 0,4,1,4 | -11 | -5 | 6 | 9 |


## onset-native-flags

**How many switches are sensitive to flags?** Flag counts requests with a first-step tie or length cap on any selected call. All gives C alone to M alone and the reverse, from P to Q. Clear excludes flagged requests. The next five columns bound the switch counts, the two signed counts on gains and their difference. Separate permits the two copies of a flagged B or O to take different grades. These are counts on fixed inputs.

| Panel | Grade | Flag | All | Clear | C to M | M to C | P | Q | Diff. | Separate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | 123 | 18/1 | 15/0 | [15,21] | [0,2] | [-43,-12] | [63,88] | [81,126] | [75,131] |
| Photo 7 | D,L | 100 | 24/1 | 20/0 | [20,28] | [0,1] | [-75,-47] | [31,53] | [81,125] | [78,128] |
| Test 3 | D | 27 | 2/0 | 1/0 | [1,2] | [0,0] | [-25,-20] | [-6,0] | [15,24] | [14,25] |
| Test 3 | L | 27 | 3/0 | 2/0 | [2,3] | [0,0] | [-31,-26] | [-5,1] | [22,31] | [21,32] |
| Test 7 | D | 24 | 2/0 | 2/0 | [2,3] | [0,0] | [-18,-10] | [-4,0] | [7,17] | [6,18] |
| Test 7 | L | 24 | 3/1 | 3/1 | [3,4] | [1,1] | [-13,-11] | [-5,-4] | [6,9] | [6,9] |


## onset-displays

**Requiring both display orders.** One and Both count questions with a gain in one order only or in both. Pairs counts image pairs contributing to Both. Within Both, a control passes if it succeeds in each order. AND counts questions switching from C alone to M alone under this rule as P changes to Q. F counts individual displays making that switch within Both. The bounds allow regrading flagged calls, including changes to eligibility, and give signed counts M minus C, their difference and the AND count.

| Panel | Grade | Questions / One | Questions / Both | Questions / Pairs | P / M | P / C | Q / M | Q / C | AND | F | Flag bounds / P | Flag bounds / Q | Flag bounds / Diff. | Flag bounds / AND |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo 3 | D,L | 99 | 80 | 52 | 26 | 50 | 53 | 39 | 3 | 10 | [-29,-20] | [12,19] | [34,46] | [2,6] |
| Photo 7 | D,L | 86 | 24 | 19 | 3 | 19 | 14 | 7 | 5 | 7 | [-17,-13] | [6,9] | [19,26] | [4,6] |
| Test 3 | D | 26 | 38 | 26 | 14 | 29 | 18 | 21 | 2 | 2 | [-15,-12] | [-4,-1] | [8,14] | [1,2] |
| Test 3 | L | 27 | 38 | 26 | 11 | 30 | 16 | 18 | 3 | 3 | [-19,-16] | [-2,0] | [14,19] | [2,3] |
| Test 7 | D | 27 | 10 | 9 | 0 | 6 | 1 | 4 | 0 | 0 | [-6,-5] | [-3,-2] | [2,4] | [0,0] |
| Test 7 | L | 33 | 6 | 6 | 0 | 5 | 1 | 1 | 1 | 1 | [-5,-4] | [-1,0] | [3,5] | [0,1] |


## onset-votes

**Which human answers count?** On the same photo requests, use the designated answer, the fraction of ten answers matching the prediction, or the consensus rule in the alternative agreement grade. Disjoint and Overlap refer to the two images' sets of nonempty normalized human answers. For $n$ requests we show $nG$, $nH_P$, $nH_Q$ and $n(H_Q-H_P)$. Gains are recomputed for every grading rule and shared across starts.

| Size | Pairs | n | Designated / Gain | Designated / P | Designated / Q | Designated / Diff. | Fraction / Gain | Fraction / P | Fraction / Q | Fraction / Diff. | Consensus / Gain | Consensus / P | Consensus / Q | Consensus / Diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | All | 1088 | 259 | -28 | 76 | 104 | 218.3 | -24.4 | 68.5 | 92.9 | 231.5 | -26.1 | 71.3 | 97.4 |
| 3B | Disjoint | 592 | 147 | -15 | 49 | 64 | 136.5 | -12.8 | 47.9 | 60.7 | 152.5 | -15.0 | 49.7 | 64.7 |
| 3B | Overlap | 496 | 112 | -13 | 27 | 40 | 81.8 | -11.6 | 20.6 | 32.2 | 79.0 | -11.1 | 21.6 | 32.7 |
| 7B | All | 1088 | 134 | -62 | 45 | 107 | 116.1 | -53.0 | 41.2 | 94.2 | 120.4 | -55.6 | 45.9 | 101.5 |
| 7B | Disjoint | 592 | 70 | -38 | 26 | 64 | 67.1 | -35.1 | 26.6 | 61.7 | 73.8 | -38.7 | 31.3 | 70.0 |
| 7B | Overlap | 496 | 64 | -24 | 19 | 43 | 49.0 | -17.9 | 14.6 | 32.5 | 46.6 | -16.9 | 14.6 | 31.5 |


## onset-vote-limits

**Varying every increment in credit.** Sharp ranges in the units of [onset-votes](timing.md#onset-votes) under a common nondecreasing vote rule with endpoints zero and one. Flag counts requests with a first-step tie or a length cap on a selected answer. The last four columns also allow these answers to take any grade, sharing B and O across starts. Each range optimizes one quantity at a time.

| Size | Pairs | Flag | Vary the vote rule / Gain | Vary the vote rule / P | Vary the vote rule / Q | Vary the vote rule / Diff. | Vary the rule and free flagged grades / Gain | Vary the rule and free flagged grades / P | Vary the rule and free flagged grades / Q | Vary the rule and free flagged grades / Diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | All | 123 | [115,258] | [-31,-15] | [43,77] | [59,105] | [112,278] | [-43,-3] | [38,88] | [47,124] |
| 3B | Disjoint | 57 | [91,156] | [-16,-9] | [37,52] | [46,66] | [88,164] | [-22,-2] | [33,58] | [38,76] |
| 3B | Overlap | 66 | [24,111] | [-16,-3] | [6,27] | [13,41] | [24,123] | [-21,1] | [5,34] | [9,50] |
| 7B | All | 100 | [69,134] | [-62,-33] | [24,51] | [57,109] | [64,147] | [-75,-27] | [17,56] | [46,126] |
| 7B | Disjoint | 41 | [51,76] | [-39,-24] | [21,34] | [45,73] | [48,79] | [-47,-22] | [17,35] | [40,81] |
| 7B | Overlap | 59 | [18,64] | [-24,-9] | [3,20] | [12,43] | [16,73] | [-32,-5] | [-1,26] | [6,55] |


## onset-rules

**How much uniformity does the reversal require?** Sharp ranges over the 1,088 photo requests in the units of [onset-votes](timing.md#onset-votes). Each group shares a rule mapping votes to credit. Rows gives its number of requests. A pair shares a rule across both images. Target groups the four requests for one image, across cues and orders. Request allows every row its own rule. Both starts always use the same rule on that row.

| Size | Group | Rows | Vary the rule by group / Gain | Vary the rule by group / P | Vary the rule by group / Q | Vary the rule by group / Diff. | Also free flagged grades / Gain | Also free flagged grades / P | Also free flagged grades / Q | Also free flagged grades / Diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Panel | 1,088 | [115,258] | [-31,-15] | [43,77] | [59,105] | [112,278] | [-43,-3] | [38,88] | [47,124] |
| 3B | Pair | 8 | [115,275] | [-60,15] | [11,109] | [50,114] | [112,300] | [-72,28] | [2,121] | [28,136] |
| 3B | Target | 4 | [115,275] | [-63,15] | [6,110] | [50,114] | [112,300] | [-75,28] | [-3,122] | [28,136] |
| 3B | Request | 1 | [115,275] | [-65,17] | [6,110] | [50,114] | [112,303] | [-77,32] | [-3,122] | [27,136] |
| 7B | Panel | 1,088 | [69,134] | [-62,-33] | [24,51] | [57,109] | [64,147] | [-75,-27] | [17,56] | [46,126] |
| 7B | Pair | 8 | [69,142] | [-72,-26] | [14,61] | [54,119] | [64,157] | [-84,-19] | [4,66] | [36,137] |
| 7B | Target | 4 | [69,143] | [-72,-26] | [13,61] | [54,119] | [64,159] | [-84,-19] | [3,66] | [36,137] |
| 7B | Request | 1 | [69,144] | [-73,-26] | [12,63] | [54,120] | [64,162] | [-85,-19] | [2,67] | [36,138] |


## onset-order

**Same features, opposite control rankings.** At 288 sites the constructed reader passes a reading if its logit is positive. The first image receives 144 or 252 sites and the same two choices of assigned weight.

| Start | B | M | C | O | Success |
| --- | ---: | ---: | ---: | ---: | ---: |
| P | -0.068 | -0.124 | 0.094 | 0.113 | 0011 |
| Q | -0.068 | 2.975 | -1.704 | 0.113 | 0101 |


## onset-exact

**Twenty distinct scalars from constant image features.** Entries are $\lfloor10{,}000z\rfloor$. The four repeated values are exactly the native B and O pairs across onsets.

| K | T | Q / B | Q / M | Q / C | Q / O | P / B | P / M | P / C | P / O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 384 | 357 | 626 | 236 | 413 | 105 | 109 | 114 | 119 |
| 96 | 96 | 344 | 602 | 227 | 398 | 344 | 375 | 360 | 398 |
| 384 | 384 | 124 | 217 | 79 | 138 | 124 | 132 | 128 | 138 |


## movement-total

**How much movement is visible without the links?** Groups and Rows count groups and records with positive gain. Groups also reports the full number of sampling units. Each interval bounds the mass changing recovery cell between P and Q. Two uses the two success totals, Four the complete cell totals. Pooled uses one weighted block. By group sums bounds within the original sampling groups. Move uses the actual links. The last column divides the grouped Two lower bound by Move in percent. A dash marks a zero denominator. Other mass columns give points on the full panel. These are bounds for fixed grades, with unrestricted reassignment within blocks.

| Panel | Positive gains / Groups | Positive gains / Rows | Positive gains / G | Pooled / Two | Pooled / Four | By group / Two | By group / Four | Linked / Move | Linked / % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old photos 3B | 95/136 | 259 | 23.81 | [5.24,23.81] | [6.43,23.81] | [8.82,14.43] | [9.38,13.60] | 9.47 | 93.20 |
| Old photos 7B | 77/136 | 134 | 12.32 | [5.06,12.32] | [5.06,12.32] | [7.54,9.74] | [8.00,9.38] | 8.27 | 91.11 |
| Receipts 3B | 32/36 | 102 | 35.42 | [6.25,35.42] | [6.25,35.42] | [7.99,22.22] | [8.68,20.14] | 9.72 | 82.14 |
| Receipts 7B | 25/36 | 47 | 16.32 | [2.78,16.32] | [2.78,16.32] | [5.90,11.46] | [6.94,11.46] | 8.33 | 70.83 |
| Pages 7B A | 117/173 | 258 | 18.22 | [0.67,10.68] | [0.74,9.64] | [4.23,6.95] | [4.27,6.78] | 4.49 | 94.19 |
| Pages Smol A | 131/173 | 260 | 19.33 | [1.76,14.74] | [1.76,13.48] | [5.06,9.44] | [5.17,9.14] | 5.35 | 94.50 |
| Pages 7B E | 97/173 | 199 | 21.02 | [0.49,9.25] | [0.49,7.94] | [3.96,6.75] | [3.96,6.64] | 4.19 | 94.48 |
| Pages Smol E | 5/173 | 5 | 0.74 | [0.00,0.11] | [0.00,0.11] | [0.00,0.00] | [0.00,0.00] | 0.00 | — |
| Familiar 7B | 76/136 | 131 | 12.04 | [4.69,12.04] | [4.69,12.04] | [7.72,9.65] | [8.09,9.28] | 8.46 | 91.30 |
| Single 7B | 65/157 | 87 | 13.85 | [5.89,13.85] | [5.89,13.85] | [8.60,10.99] | [9.24,10.99] | 9.71 | 88.52 |


## movement-groups

**How much comes from groups with several gains?** Min. sets the minimum number of positive-gain records in a group. Groups counts qualifying groups and Rows their positive records. Compute eligibility locally before aggregating. Excluded groups contribute zero at their original weights. Old photos and Receipts use the default grades from the earlier separate executions. Pages uses ANLS (A) and string agreement (E) from the paired page comparison. Familiar and Single use the designated grades of the primary layouts in the paired photo comparison. Each row uses its own paired readings.

| Panel | Min. | Positive gains / Groups | Positive gains / Rows | Positive gains / G | Pooled / Two | Pooled / Four | By group / Two | By group / Four | Linked / Move | Linked / % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old photos 3B | 2 | 76 | 240 | 22.06 | [5.06,22.06] | [6.25,22.06] | [8.55,14.15] | [9.10,13.33] | 9.19 | 93.00 |
|  | 3 | 46 | 180 | 16.54 | [4.04,16.54] | [4.69,16.54] | [6.43,11.67] | [6.71,10.85] | 6.80 | 94.59 |
| Old photos 7B | 2 | 36 | 93 | 8.55 | [3.40,8.55] | [3.40,8.55] | [4.78,6.99] | [5.24,6.62] | 5.51 | 86.67 |
|  | 3 | 14 | 49 | 4.50 | [1.93,4.50] | [1.93,4.50] | [2.57,3.77] | [2.85,3.49] | 3.12 | 82.35 |
| Receipts 3B | 2 | 28 | 98 | 34.03 | [5.56,34.03] | [5.56,34.03] | [7.29,21.53] | [7.99,19.44] | 9.03 | 80.77 |
|  | 3 | 20 | 82 | 28.47 | [4.86,28.47] | [4.86,28.47] | [5.56,19.10] | [6.25,17.01] | 7.29 | 76.19 |
| Receipts 7B | 2 | 14 | 36 | 12.50 | [1.74,12.50] | [1.74,12.50] | [3.47,9.03] | [4.51,9.03] | 5.90 | 58.82 |
|  | 3 | 5 | 18 | 6.25 | [1.04,6.25] | [1.04,6.25] | [1.74,5.21] | [2.78,5.21] | 2.78 | 62.50 |
| Pages 7B A | 2 | 71 | 212 | 13.40 | [0.71,8.06] | [0.71,7.16] | [3.28,5.96] | [3.33,5.79] | 3.54 | 92.64 |
|  | 3 | 37 | 144 | 7.72 | [0.07,4.23] | [0.16,4.02] | [1.98,3.69] | [2.02,3.61] | 2.23 | 88.47 |
| Pages Smol A | 2 | 77 | 206 | 12.71 | [1.12,10.81] | [1.12,9.60] | [3.18,7.18] | [3.26,6.89] | 3.43 | 92.68 |
|  | 3 | 34 | 120 | 5.88 | [0.41,4.49] | [0.41,4.00] | [1.01,3.54] | [1.04,3.29] | 1.20 | 83.82 |
| Pages 7B E | 2 | 54 | 156 | 14.27 | [0.72,6.99] | [0.72,6.14] | [2.92,5.71] | [2.92,5.60] | 3.15 | 92.66 |
|  | 3 | 27 | 102 | 8.31 | [0.13,3.46] | [0.23,3.35] | [1.40,3.23] | [1.40,3.12] | 1.40 | 100.00 |
| Pages Smol E | 2 | 0 | 0 | 0.00 | [0.00,0.00] | [0.00,0.00] | [0.00,0.00] | [0.00,0.00] | 0.00 | — |
|  | 3 | 0 | 0 | 0.00 | [0.00,0.00] | [0.00,0.00] | [0.00,0.00] | [0.00,0.00] | 0.00 | — |
| Familiar 7B | 2 | 35 | 90 | 8.27 | [3.22,8.27] | [3.22,8.27] | [4.96,6.89] | [5.33,6.53] | 5.70 | 87.10 |
|  | 3 | 13 | 46 | 4.23 | [1.56,4.23] | [1.65,4.23] | [2.30,3.49] | [2.48,3.22] | 2.85 | 80.65 |
| Single 7B | 2 | 18 | 40 | 6.37 | [3.03,6.37] | [3.34,6.37] | [3.34,5.73] | [3.98,5.73] | 4.46 | 75.00 |
|  | 3 | 4 | 12 | 1.91 | [1.11,1.91] | [1.27,1.91] | [1.11,1.91] | [1.27,1.91] | 1.27 | 87.50 |
