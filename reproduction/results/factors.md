# Eight combinations of sites, prefix and suffix

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [The three comparisons specified before reading the new pairs.](#factor-tests)
- [Eight readings on the text-matched pairs.](#factor-cells)
- [Preview errors and success on corrections.](#factor-slices)
- [Isolated success and defeat after removal.](#factor-omit)
- [All joint patterns on gains.](#factor-grid)
- [Balancing the prefix in each context.](#factor-balance)
- [How the set of gains changes.](#factor-sets)
- [The four pairings on each set of gains.](#factor-profiles)
- [Measured replay of the extra grade requests.](#factor-screen)
- [Differences in marginal contributions.](#factor-margins)
- [Exact grade requirements after six readings.](#factor-cost)
- [Average contributions on the 226 pairs.](#factor-effects)

## factor-tests

**The three comparisons specified before reading the new pairs.** Within gains, count left-only and right-only successes and contributing pairs. Divide the signed net by the number of gains for the percentage or by all 1,808 requests for the estimate in points. SD is the bootstrap standard deviation. Low and High are simultaneous 95% limits. Flag ranges are attainable net counts on the recorded inputs when grades on marked calls are free, including gain selection.

| Difference | Left only / n | Left only / Pairs | Right only / n | Right only / Pairs | Net | % | Full panel, points / Est. | Full panel, points / SD | Full panel, points / Low | Full panel, points / High | Flag range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100-010 | 171 | 104 | 5 | 5 | +166 | 73.5 | 9.18 | 0.86 | 7.19 | 11.17 | [147,180] |
| 001-010 | 147 | 102 | 3 | 3 | +144 | 63.7 | 7.96 | 0.69 | 6.36 | 9.57 | [124,158] |
| 100-001 | 49 | 31 | 27 | 22 | +22 | 9.7 | 1.22 | 0.65 | -0.29 | 2.73 | [8,37] |


## factor-cells

**Eight readings on the text-matched pairs.** For both sets of successes, $n/p$ gives requests and distinct pairs. Percentages use all requests or all gains respectively. Each range allows arbitrary grades on flagged calls. First and Any count top ties on the first or any active decision. Cap counts failures to stop. Stop counts stops exactly at the limit. Flag counts the union of Any and Cap. The last five columns use all requests.

| Bits | Correct overall / n/p | Correct overall / % | Correct overall / Range | Correct on gains / n/p | Correct on gains / % | Correct on gains / Range | Decoding / First | Decoding / Any | Decoding / Cap | Decoding / Stop | Decoding / Flag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 1130/220 | 62.5 | [1115,1158] | 0/0 | 0.0 | [0,0] | 42 | 43 | 0 | 0 | 43 |
| 001 | 1342/220 | 74.2 | [1334,1365] | 153/105 | 67.7 | [137,167] | 26 | 31 | 0 | 0 | 31 |
| 010 | 793/210 | 43.9 | [782,821] | 9/9 | 4.0 | [6,17] | 35 | 39 | 0 | 0 | 39 |
| 011 | 1197/218 | 66.2 | [1188,1223] | 91/71 | 40.3 | [78,103] | 30 | 35 | 0 | 0 | 35 |
| 100 | 1259/219 | 69.6 | [1249,1283] | 175/105 | 77.4 | [162,187] | 31 | 34 | 0 | 0 | 34 |
| 101 | 1412/218 | 78.1 | [1405,1430] | 202/118 | 89.4 | [182,221] | 20 | 25 | 0 | 0 | 25 |
| 110 | 953/212 | 52.7 | [944,987] | 79/47 | 35.0 | [74,93] | 43 | 43 | 0 | 0 | 43 |
| 111 | 1295/218 | 71.6 | [1284,1309] | 226/128 | 100.0 | [206,242] | 21 | 25 | 0 | 0 | 25 |


## factor-slices

**Preview errors and success on corrections.** The first four columns give requests and pairs. Ties concern preview scores. Six votes requires that many for the designated answer on both images. The remaining columns count individual successes and signed M minus C differences on ordinary gains. The letters give the starts used for M and C respectively. The subsets overlap.

| Subset | Requests and pairs / Total | Requests and pairs / Errors | Requests and pairs / Ties | Requests and pairs / Gains | Singles / 100 | Singles / 010 | Singles / 001 | Net on gains / PP | Net on gains / QQ | Net on gains / QP | Net on gains / PQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full panel | 1808/226 | 50/13 | 4/1 | 226/128 | 175 | 9 | 153 | -84 | +74 | -22 | +12 |
| Six votes | 1400/175 | 38/10 | 4/1 | 176/99 | 137 | 7 | 122 | -59 | +60 | -15 | +16 |
| Presence | 904/226 | 25/13 | 2/1 | 69/53 | 54 | 6 | 38 | -27 | +3 | -16 | -8 |
| Absence | 904/226 | 25/13 | 2/1 | 157/112 | 121 | 3 | 115 | -57 | +71 | -6 | +20 |
| Preview right | 1758/226 | – | – | 226/128 | 175 | 9 | 153 | -84 | +74 | -22 | +12 |
| Preview wrong | 50/13 | – | – | 0/0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## factor-omit

**Isolated success and defeat after removal.** On gains, the first bit marks isolated success, the second failure after removal. Only gives exclusive single successes. Required also demands failure of every configuration without it. Lost gives failures after removal. Min. groups gains by fewest successful changes. Cells give requests and pairs or ranges in requests.

| Change | Alone succeeds, omission fails / 00 | Alone succeeds, omission fails / 01 | Alone succeeds, omission fails / 10 | Alone succeeds, omission fails / 11 | Only | Required | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Counts | 21/16 | 30/24 | 70/58 | 105/73 | 47/31 | 43/28 | 135/91 |
|  | [15,29] | [20,41] | [61,76] | [99,114] | [43,53] | [39,49] | [124,148] |
| Prefix | 194/115 | 23/18 | 8/8 | 1/1 | 1/1 | 0/0 | 24/18 |
|  | [172,213] | [16,33] | [5,16] | [1,3] | [1,3] | [0,1] | [17,34] |
| Suffix | 33/22 | 40/29 | 46/35 | 107/80 | 23/19 | 22/18 | 147/103 |
|  | [31,37] | [31,47] | [43,57] | [87,119] | [16,35] | [15,34] | [122,161] |
| Min. 1 | 203/119 | [186,220] |  |  |  |  |  |
| Min. 2 | 16/14 | [12,22] |  |  |  |  |  |
| Min. 3 | 7/6 | [2,14] |  |  |  |  |  |


## factor-grid

**All joint patterns on gains.** Row bits record successes of 100, 010 and 001. Column bits record failures of 011, 101 and 110. Each cell gives requests and pairs above the attainable request range. Only request counts add over cells. Different endpoints may need different assignments.

| Pass vs. Fail | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 0/0 | 1/1 | 1/1 | 2/2 | 0/0 | 11/9 | 1/1 | 7/6 |
|  | [0,1] | [1,3] | [1,1] | [2,4] | [0,1] | [6,16] | [1,1] | [2,14] |
| 001 | 0/0 | 11/9 | 1/1 | 0/0 | 0/0 | 10/9 | 0/0 | 1/1 |
|  | [0,2] | [6,16] | [1,1] | [0,1] | [0,0] | [7,19] | [0,0] | [1,4] |
| 010 | 0/0 | 1/1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | [0,0] | [1,2] | [0,0] | [0,0] | [0,0] | [0,1] | [0,0] | [0,1] |
| 011 | 0/0 | 3/3 | 1/1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
|  | [0,1] | [0,4] | [1,1] | [0,0] | [0,0] | [0,1] | [0,0] | [0,1] |
| 100 | 2/2 | 1/1 | 1/1 | 0/0 | 24/18 | 12/11 | 2/2 | 5/5 |
|  | [1,4] | [1,1] | [1,1] | [0,0] | [20,28] | [11,18] | [1,3] | [3,7] |
| 101 | 23/21 | 41/36 | 1/1 | 0/0 | 18/16 | 40/37 | 0/0 | 1/1 |
|  | [20,28] | [33,44] | [1,2] | [0,0] | [16,23] | [33,44] | [0,1] | [0,4] |
| 110 | 0/0 | 0/0 | 0/0 | 0/0 | 2/2 | 0/0 | 0/0 | 0/0 |
|  | [0,0] | [0,0] | [0,0] | [0,0] | [2,4] | [0,1] | [0,1] | [0,1] |
| 111 | 1/1 | 0/0 | 0/0 | 0/0 | 1/1 | 0/0 | 0/0 | 0/0 |
|  | [0,2] | [0,1] | [0,0] | [0,0] | [1,2] | [0,2] | [0,0] | [0,1] |


## factor-balance

**Balancing the prefix in each context.** BO records the outcomes with 000 and 111. Each block gives the same five contrasts. The left reading in the first four balances the prefix while fixing counts and suffix sums. The last contrasts a suffix change alone against 111. The second column counts requests and distinct pairs in the block. Left and Right in the ranges refer to the corresponding exclusive successes. Flagged answers can change strata as well as contrasts.

| BO | n/p | Difference | Left only / n | Left only / Pairs | Right only / n | Right only / Pairs | Net | Flag ranges / Left | Flag ranges / Right | Flag ranges / Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 1808/226 | 000-010 | 365 | 169 | 28 | 20 | +337 | [343,399] | [23,49] | [294,376] |
|  |  | 001-011 | 186 | 125 | 41 | 33 | +145 | [174,211] | [34,63] | [111,177] |
|  |  | 100-110 | 326 | 166 | 20 | 17 | +306 | [301,357] | [18,39] | [262,339] |
|  |  | 101-111 | 153 | 99 | 36 | 25 | +117 | [146,172] | [26,50] | [96,146] |
|  |  | 001-111 | 141 | 92 | 94 | 55 | +47 | [129,165] | [84,104] | [25,81] |
| 00 | 452/152 | 000-010 | 0 | 0 | 19 | 13 | -19 | [0,0] | [17,32] | [-32,-17] |
|  |  | 001-011 | 96 | 72 | 1 | 1 | +95 | [83,120] | [1,15] | [68,119] |
|  |  | 100-110 | 13 | 12 | 9 | 8 | +4 | [9,33] | [6,23] | [-14,27] |
|  |  | 101-111 | 136 | 91 | 0 | 0 | +136 | [127,155] | [0,0] | [127,155] |
|  |  | 001-111 | 114 | 79 | 0 | 0 | +114 | [102,137] | [0,0] | [102,137] |
| 01 | 226/128 | 000-010 | 0 | 0 | 9 | 9 | -9 | [0,0] | [6,17] | [-17,-6] |
|  |  | 001-011 | 71 | 61 | 9 | 8 | +62 | [66,82] | [8,15] | [51,74] |
|  |  | 100-110 | 100 | 77 | 4 | 4 | +96 | [84,110] | [4,7] | [77,106] |
|  |  | 101-111 | 0 | 0 | 24 | 18 | -24 | [0,0] | [17,34] | [-34,-17] |
|  |  | 001-111 | 0 | 0 | 73 | 43 | -73 | [0,0] | [65,81] | [-81,-65] |
| 10 | 61/45 | 000-010 | 32 | 27 | 0 | 0 | +32 | [22,52] | [0,0] | [22,52] |
|  |  | 001-011 | 4 | 4 | 19 | 14 | -15 | [2,12] | [16,24] | [-22,-4] |
|  |  | 100-110 | 9 | 8 | 6 | 6 | +3 | [6,15] | [6,11] | [-5,9] |
|  |  | 101-111 | 17 | 17 | 0 | 0 | +17 | [12,27] | [0,0] | [12,27] |
|  |  | 001-111 | 27 | 26 | 0 | 0 | +27 | [19,37] | [0,0] | [19,37] |
| 11 | 1069/214 | 000-010 | 333 | 161 | 0 | 0 | +333 | [316,355] | [0,0] | [316,355] |
|  |  | 001-011 | 15 | 15 | 12 | 12 | +3 | [10,17] | [7,19] | [-9,10] |
|  |  | 100-110 | 204 | 125 | 1 | 1 | +203 | [189,218] | [1,3] | [186,217] |
|  |  | 101-111 | 0 | 0 | 12 | 10 | -12 | [0,0] | [9,17] | [-17,-9] |
|  |  | 001-111 | 0 | 0 | 21 | 19 | -21 | [0,0] | [16,28] | [-28,-16] |


## factor-sets

**How the set of gains changes.** Within each row count total gains, gains kept from the ordinary comparison, losses from it and additions to it. Overlapping groups count once within each column. Entries give requests and pairs, then ranges in requests. Shared intersects the balanced and skewed sets. One way excludes ordinary gains also made in the other direction. Dashes mark omitted or redundant bounds.

| Gains | Requests and pairs / Total | Requests and pairs / Kept | Requests and pairs / Lost | Requests and pairs / Added | Flag ranges in requests / Total | Flag ranges in requests / Kept | Flag ranges in requests / Lost | Flag ranges in requests / Added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 226/128 | 226/128 | 0/0 | 0/0 | [206,242] | – | – | – |
| Balanced | 338/169 | 202/118 | 24/18 | 136/91 | [316,362] | [182,221] | [17,34] | [127,155] |
| Skewed | 550/193 | 217/125 | 9/9 | 333/161 | [523,571] | [193,233] | [6,17] | [316,355] |
| Shared | 194/115 | 194/115 | 32/24 | 0/0 | [172,213] | [172,213] | [22,48] | [0,0] |
| One way | 204/120 | 204/120 | 22/18 | 0/0 | – | – | – | – |


## factor-profiles

**The four pairings on each set of gains.** M and C use the first and second letters respectively. Count exclusive successes and their contributing pairs. Net is M only minus C only. QP on Balanced and PQ on Skewed hold nominal prefix sums fixed across all arms. Other rows help distinguish a new control pairing from a change of eligibility. Flag ranges are in requests and cover the original eight grades. The one-way check uses a ninth grade and has no such bounds here.

| Gains | Pair | M only / n | M only / Pairs | C only / n | C only / Pairs | Net | Flag ranges / M only | Flag ranges / C only | Flag ranges / Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | PP | 21 | 16 | 105 | 73 | -84 | [15,29] | [99,114] | [-99,-70] |
|  | QQ | 107 | 80 | 33 | 22 | +74 | [87,119] | [31,37] | [50,88] |
|  | QP | 27 | 22 | 49 | 31 | -22 | [18,39] | [47,55] | [-37,-8] |
|  | PQ | 60 | 50 | 48 | 34 | +12 | [47,69] | [45,56] | [-9,24] |
| Balanced | PP | 30 | 25 | 108 | 75 | -78 | [22,39] | [99,123] | [-101,-60] |
|  | QQ | 195 | 127 | 30 | 21 | +165 | [173,206] | [27,36] | [137,179] |
|  | QP | 107 | 77 | 45 | 29 | +62 | [95,120] | [43,55] | [40,77] |
|  | PQ | 73 | 58 | 48 | 35 | +25 | [58,85] | [44,60] | [-2,41] |
| Skewed | PP | 28 | 19 | 120 | 84 | -92 | [23,41] | [108,126] | [-103,-67] |
|  | QQ | 287 | 146 | 40 | 27 | +247 | [258,308] | [35,44] | [214,273] |
|  | QP | 36 | 26 | 56 | 35 | -20 | [29,53] | [52,62] | [-33,1] |
|  | PQ | 229 | 131 | 54 | 38 | +175 | [209,249] | [47,61] | [148,202] |
| Shared | PP | 12 | 10 | 94 | 67 | -82 | [7,19] | [85,105] | [-98,-66] |
|  | QQ | 102 | 77 | 26 | 20 | +76 | [84,113] | [22,31] | [53,91] |
|  | QP | 21 | 17 | 39 | 26 | -18 | [14,32] | [36,47] | [-33,-4] |
|  | PQ | 54 | 46 | 42 | 31 | +12 | [43,62] | [36,51] | [-8,26] |
| One way | PP | 17 | 13 | 95 | 66 | -78 | – | – | – |
|  | QQ | 98 | 76 | 31 | 21 | +67 | – | – | – |
|  | QP | 23 | 20 | 44 | 28 | -21 | – | – | – |
|  | PQ | 52 | 44 | 42 | 30 | +10 | – | – | – |


## factor-screen

**Measured replay of the extra grade requests.** All counts candidate grades. Eligible keeps B errors for the balanced comparison, O successes for the skewed one and ordinary gains for the reverse calculation. Read adds the disagreement test. Unique counts requests touched. Percentages divide Read by Eligible. The signed totals use the original full-panel denominator. Same covers PP and QQ. Cross covers QP and PQ. The last four columns equal the corresponding dense calculations.

| Task | Target | Extra grades / All | Extra grades / Eligible | Extra grades / Read | Extra grades / Unique | Extra grades / % | Signed differences, points / PP | Signed differences, points / QQ | Signed differences, points / QP | Signed differences, points / PQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | Both | 3616 | 1973 | 528 | 485 | 26.8 | – | – | 3.43 | 9.68 |
| Fixed | Balanced | 1808 | 678 | 193 | 193 | 28.5 | – | – | 3.43 | – |
| Fixed | Skewed | 1808 | 1295 | 335 | 335 | 25.9 | – | – | – | 9.68 |
| Reverse | All four | 1808 | 226 | 183 | 183 | 81.0 | -4.31 | 3.71 | -1.16 | 0.55 |
| Reverse | Same | 1808 | 226 | 182 | 182 | 80.5 | -4.31 | 3.71 | – | – |
| Reverse | Cross | 1808 | 226 | 141 | 141 | 62.4 | – | – | -1.16 | 0.55 |


## factor-margins

**Differences in marginal contributions.** The letters $r,j,s$ denote counts, prefix and suffix respectively. Alone compares the two single changes. Removal compares the two losses upon removal. Mean gives the difference in contributions averaged over all six orders. The first two columns in each block are the endpoints across common symmetric weights. Photos use numbers of answers and their averages. Pages use points over the full panel for ANLS (A) and exact agreement (E). Text denotes the new 226 pairs. These comparisons are descriptive.

| Panel | Pair | On ordinary gains / Alone | On ordinary gains / Removal | On ordinary gains / Mean | Overall / Alone | Overall / Removal | Overall / Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | s-r | -8 | -11 | -9.5 | 68 | 117 | 92.5 |
| Single | s-r | -14 | -8 | -11.0 | 23 | 67 | 45.0 |
| Text | s-r | -22 | 12 | -5.0 | 83 | 244 | 163.5 |
|  | s-j | 144 | 123 | 133.5 | 549 | 459 | 504.0 |
|  | r-j | 166 | 111 | 138.5 | 466 | 215 | 340.5 |
| Pages 7B A | s-r | -13.450 | -12.316 | -12.883 | -12.291 | -9.602 | -10.946 |
| Pages Smol A | s-r | -13.268 | -10.651 | -11.959 | -15.664 | -12.200 | -13.932 |
| Pages 7B E | s-r | -16.765 | -16.018 | -16.391 | -15.633 | -13.240 | -14.436 |
| Pages Smol E | s-r | -0.690 | -0.690 | -0.690 | -5.063 | -5.483 | -5.273 |


## factor-cost

**Exact grade requirements after six readings.** Single counts requests with $o>b$, one lookup each. Orders needs both new grades on these requests. Fixed covers the two signed comparisons with the prefix allocation fixed even on the anchors. Shared counts lookups needed by both tasks. Extra splits the additional lookups outside ordinary gains into 101 and 010. Union counts all required grades. Rows counts distinct requests touched. The percentage is Union divided by $2n$. In these runs only Text has both grades. See the comparison on the same allocated sites for the later grids. Counts are per layout. Pages use ANLS.

| Panel | n | Single | Orders | Fixed | Shared | Extra | Union | Rows | 2n | % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 131 | 262 | 306 | 115 | 65/126 | 453 | 322 | 2176 | 20.8 |
| Single | 628 | 87 | 174 | 163 | 68 | 26/69 | 269 | 182 | 1256 | 21.4 |
| Pages 7B | 834 | 258 | 516 | 485 | 435 | 13/37 | 566 | 308 | 1668 | 33.9 |
| Pages Smol | 834 | 260 | 520 | 501 | 408 | 50/43 | 613 | 347 | 1668 | 36.8 |
| Text | 1808 | 226 | 452 | 528 | 184 | 117/227 | 796 | 570 | 3616 | 22.0 |


## factor-effects

**Average contributions on the 226 pairs.** Average each change in correct answers over all six orders. The unrounded entries sum to the gain count or the overall improvement of 111 over 000.

| Target | Counts | Prefix | Suffix | Total |
| --- | ---: | ---: | ---: | ---: |
| On gains | 123.17 | -15.33 | 118.17 | +226 |
| Overall | 114.00 | -226.50 | 277.50 | +165 |
