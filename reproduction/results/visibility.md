# Checking whether the object separates the photographs

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Two masked inspections of each original photo and phrase.](#visibility-letters)
- [Where the two inspections disagree.](#visibility-matrix)
- [Recounting gains after the visibility check.](#visibility-sets)
- [How often do both signs hold?](#visibility-joint)
- [How much depends on the cues we keep?](#visibility-tests)
- [Presence and absence on the same cues.](#visibility-break)
- [Contributions by the two judgments.](#visibility-pieces)
- [Is it enough to change the mix of questions?](#visibility-mixture)
- [Which decisions change with simulation?](#visibility-frequency)
- [A lower bound without simulated draws.](#visibility-edges)

## visibility-letters

**Two masked inspections of each original photo and phrase.** F, S, T and U denote Familiar, Single, Two cues and the fourth panel at its original wording. Each cue gives two judgments per pass, one for each photo. Y, N and U denote visible, no instance discernible and uncertain. Cross-tabulate the responses to each item. Same counts matches. The final three columns count cues matching their designation in each pass and in both.

| Set | Cues | Y in 1 / Y | Y in 1 / N | Y in 1 / U | N in 1 / Y | N in 1 / N | N in 1 / U | U in 1 / Y | U in 1 / N | U in 1 / U | Same | Cues aligned / 1 | Cues aligned / 2 | Cues aligned / Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | 272 | 227 | 0 | 4 | 0 | 255 | 1 | 4 | 11 | 42 | 524 | 202 | 206 | 199 |
| S | 157 | 126 | 0 | 1 | 0 | 147 | 2 | 4 | 2 | 32 | 305 | 110 | 114 | 108 |
| T | 452 | 393 | 0 | 4 | 0 | 429 | 5 | 8 | 4 | 61 | 883 | 358 | 363 | 352 |
| U | 174 | 145 | 0 | 4 | 0 | 171 | 1 | 3 | 1 | 23 | 339 | 136 | 135 | 131 |
| All | 1055 | 891 | 0 | 13 | 0 | 1002 | 9 | 19 | 18 | 158 | 2051 | 806 | 818 | 790 |


## visibility-matrix

**Where the two inspections disagree.** Read the first letter for the designated positive image, the second for its partner. Columns give the status in pass 1. Within each entry read counts for pass 2 in column order, including uncertain for U on either side. Alignment requires YN. Each full row sums to the number of cues.

| Set | YN | NY | YY | NN | Uncertain |
| --- | ---: | ---: | ---: | ---: | ---: |
| F | 199/0/0/0/3 | 0/0/0/0/0 | 0/0/3/0/0 | 0/0/0/13/0 | 7/0/3/3/41 |
| S | 108/0/0/0/2 | 0/0/0/0/0 | 0/0/3/0/0 | 0/0/0/6/0 | 6/0/0/0/32 |
| T | 352/0/0/0/6 | 0/0/0/0/0 | 0/0/4/0/1 | 0/0/0/16/2 | 11/0/0/0/60 |
| U | 131/0/0/0/5 | 0/1/0/0/0 | 0/0/2/0/0 | 0/0/0/9/0 | 4/0/0/0/22 |
| All | 790/0/0/0/16 | 0/1/0/0/0 | 0/0/12/0/1 | 0/0/0/44/2 | 28/0/3/3/155 |


## visibility-sets

**Recounting gains after the visibility check.** Full uses all cues, 1 and 2 require alignment in that pass, Both requires it twice, Out includes the remaining cues. Pairs counts pairs contributing at least one cue. Among $n$ requests there are Err. preview misses, $g$ gains of 111 over 000 and Bad gains despite a miss. PP and QQ give M minus C as counts overall, on these gains and separately for gains on each polarity.

| Set | Rule | Pairs | Cues | n | Err. | g | Bad | Overall / PP | Overall / QQ | Gains / PP | Gains / QQ | With / PP | With / QQ | Without / PP | Without / QQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | Full | 136 | 272 | 1088 | 58 | 131 | 3 | -26 | +211 | -59 | +40 | -28 | +5 | -31 | +35 |
|  | 1 | 125 | 202 | 808 | 18 | 93 | 0 | -31 | +145 | -45 | +25 | -19 | +2 | -26 | +23 |
|  | 2 | 127 | 206 | 824 | 18 | 98 | 0 | -36 | +156 | -49 | +29 | -20 | +3 | -29 | +26 |
|  | Both | 125 | 199 | 796 | 18 | 91 | 0 | -32 | +145 | -46 | +24 | -20 | +1 | -26 | +23 |
|  | Out | 62 | 73 | 292 | 40 | 40 | 3 | +6 | +66 | -13 | +16 | -8 | +4 | -5 | +12 |
| S | Full | 157 | 157 | 628 | 42 | 87 | 0 | -19 | +109 | -45 | +23 | -24 | +2 | -21 | +21 |
|  | 1 | 110 | 110 | 440 | 8 | 60 | 0 | -23 | +90 | -30 | +22 | -13 | +3 | -17 | +19 |
|  | 2 | 114 | 114 | 456 | 12 | 62 | 0 | -21 | +91 | -31 | +23 | -13 | +3 | -18 | +20 |
|  | Both | 108 | 108 | 432 | 8 | 60 | 0 | -23 | +91 | -30 | +22 | -13 | +3 | -17 | +19 |
|  | Out | 49 | 49 | 196 | 34 | 27 | 0 | +4 | +18 | -15 | +1 | -11 | -1 | -4 | +2 |
| T | Full | 226 | 452 | 1808 | 50 | 226 | 0 | -62 | +389 | -84 | +74 | -27 | +3 | -57 | +71 |
|  | 1 | 212 | 358 | 1432 | 18 | 181 | 0 | -64 | +295 | -72 | +52 | -24 | 0 | -48 | +52 |
|  | 2 | 212 | 363 | 1452 | 30 | 183 | 0 | -59 | +302 | -71 | +54 | -23 | +1 | -48 | +53 |
|  | Both | 210 | 352 | 1408 | 18 | 180 | 0 | -61 | +288 | -71 | +52 | -23 | 0 | -48 | +52 |
|  | Out | 84 | 100 | 400 | 32 | 46 | 0 | -1 | +101 | -13 | +22 | -4 | +3 | -9 | +19 |
| U | Full | 174 | 174 | 696 | 16 | 78 | 1 | -6 | +139 | -28 | +23 | -12 | +1 | -16 | +22 |
|  | 1 | 136 | 136 | 544 | 8 | 60 | 0 | -5 | +99 | -21 | +16 | -10 | -1 | -11 | +17 |
|  | 2 | 135 | 135 | 540 | 8 | 57 | 0 | -7 | +96 | -22 | +13 | -10 | -1 | -12 | +14 |
|  | Both | 131 | 131 | 524 | 8 | 57 | 0 | -7 | +92 | -22 | +13 | -10 | -1 | -12 | +14 |
|  | Out | 43 | 43 | 172 | 8 | 21 | 1 | +1 | +47 | -6 | +10 | -2 | +2 | -4 | +8 |
| All | Full | 693 | 1055 | 4220 | 166 | 522 | 4 | -113 | +848 | -216 | +160 | -91 | +11 | -125 | +149 |
|  | 1 | 583 | 806 | 3224 | 52 | 394 | 0 | -123 | +629 | -168 | +115 | -66 | +4 | -102 | +111 |
|  | 2 | 588 | 818 | 3272 | 68 | 400 | 0 | -123 | +645 | -173 | +119 | -66 | +6 | -107 | +113 |
|  | Both | 574 | 790 | 3160 | 52 | 388 | 0 | -123 | +616 | -169 | +111 | -66 | +3 | -103 | +108 |
|  | Out | 238 | 265 | 1060 | 114 | 134 | 4 | +10 | +232 | -47 | +49 | -25 | +8 | -22 | +41 |


## visibility-joint

**How often do both signs hold?** Among 100,000 draws of pairs, count negative PP and positive QQ on gains using Both in [visibility-sets](visibility.md#visibility-sets). All combines counts across panels. F and S requires the signs in each of the first two panels. The last column requires them for every allowed grading in a draw.

| Set | Fixed grades | All regradings |
| --- | ---: | ---: |
| F | 99766 | 97088 |
| S | 99995 | 99965 |
| T | 99999 | 99945 |
| U | 98231 | 79076 |
| All | 100000 | 100000 |
| F and S | 99761 | 97054 |


## visibility-tests

**How much depends on the cues we keep?** PP and QQ are M minus C on gains. For the other rows subtract the second reading from the first on gains (kept) or overall. Bold requires a common strict sign for the simultaneous limits and separate flag bounds on Both. Restore any cues allows an arbitrary subset of Out to reenter with recorded or free flagged grades. The last four columns give the minimum number of cues whose removal erases the recorded strict sign at fixed grades (Fix) or allowing flagged grades to vary (Var).

| Set | Net | Both passes aligned / Count | Both passes aligned / Limits | Both passes aligned / Flags | Restore any cues / Fixed | Restore any cues / Flags | Full / Fix | Full / Var | Both / Fix | Both / Var |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | PP | **-46** | [-74.58,-17.42] | [-57,-35] | [-64,-41] | [-76,-29] | 43 | 32 | 31 | 23 |
|  | QQ | **+24** | $[0^+,48.00]$ | [15,34] | [20,44] | [11,58] | 32 | 21 | 20 | 12 |
| S | PP | **-30** | [-48.00,-12.00] | [-36,-26] | [-45,-30] | [-54,-25] | 36 | 32 | 26 | 23 |
|  | QQ | **+22** | [4.75,39.25] | [20,29] | [17,28] | [12,36] | 21 | 14 | 20 | 18 |
| T | PP | **-71** | [-106.15,-35.85] | [-84,-63] | [-89,-66] | [-102,-55] | 64 | 52 | 55 | 48 |
|  | QQ | **+52** | [18.51,85.49] | [38,61] | [47,79] | [32,93] | 57 | 36 | 40 | 28 |
| U | PP | **-22** | [-41.92,-2.08] | [-25,-16] | [-31,-19] | [-37,-11] | 21 | 13 | 16 | 11 |
|  | QQ | +13 | [-4.49,30.49] | [6,21] | [11,25] | [4,34] | 17 | 8 | 10 | 3 |
| All | PP | **-169** | [-221.72,-116.28] | [-202,-140] | [-229,-156] | [-269,-120] | 164 | 129 | 128 | 105 |
|  | QQ | **+111** | [62.97,159.03] | [79,145] | [95,176] | [59,221] | 127 | 79 | 90 | 61 |
|  | 001−100 | **+128** | [54.65,201.35] | [78,180] | [96,254] | [27,318] | 132 | 68 | 66 | 38 |
|  | 001−100, kept | **-48** | [-88.99,-7.01] | [-72,-17] | [-69,-27] | [-97,12] | 26 | 4 | 30 | 9 |
|  | 001−101 | **-108** | [-170.01,-45.99] | [-161,-57] | [-161,-69] | [-228,-5] | 65 | 28 | 59 | 28 |
|  | 001−101, kept | **-97** | [-135.49,-58.51] | [-117,-78] | [-120,-93] | [-144,-72] | 94 | 72 | 79 | 61 |
|  | 101−111 | **+176** | [122.75,229.25] | [132,229] | [156,283] | [102,352] | 206 | 151 | 143 | 104 |


## visibility-break

**Presence and absence on the same cues.** Each polarity contributes two requests per cue. Read Set, Rule, Err., $g$ and Bad as in [visibility-sets](visibility.md#visibility-sets). All P and All Q give M minus C overall under PP and QQ. The last two entries in each block restrict the count to gains. Subtract Both from Full to recover Out.

| Set | Rule | Cues | With / Err. | With / g | With / Bad | With / All P | With / All Q | With / PP | With / QQ | Without / Err. | Without / g | Without / Bad | Without / All P | Without / All Q | Without / PP | Without / QQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | Full | 272 | 29 | 45 | 2 | -21 | +63 | -28 | +5 | 29 | 86 | 1 | -5 | +148 | -31 | +35 |
|  | 1 | 202 | 9 | 30 | 0 | -21 | +37 | -19 | +2 | 9 | 63 | 0 | -10 | +108 | -26 | +23 |
|  | 2 | 206 | 9 | 31 | 0 | -23 | +41 | -20 | +3 | 9 | 67 | 0 | -13 | +115 | -29 | +26 |
|  | Both | 199 | 9 | 29 | 0 | -22 | +36 | -20 | +1 | 9 | 62 | 0 | -10 | +109 | -26 | +23 |
| S | Full | 157 | 21 | 38 | 0 | -12 | +29 | -24 | +2 | 21 | 49 | 0 | -7 | +80 | -21 | +21 |
|  | 1 | 110 | 4 | 22 | 0 | -12 | +20 | -13 | +3 | 4 | 38 | 0 | -11 | +70 | -17 | +19 |
|  | 2 | 114 | 6 | 23 | 0 | -9 | +20 | -13 | +3 | 6 | 39 | 0 | -12 | +71 | -18 | +20 |
|  | Both | 108 | 4 | 22 | 0 | -12 | +21 | -13 | +3 | 4 | 38 | 0 | -11 | +70 | -17 | +19 |
| T | Full | 452 | 25 | 69 | 0 | -21 | +88 | -27 | +3 | 25 | 157 | 0 | -41 | +301 | -57 | +71 |
|  | 1 | 358 | 9 | 58 | 0 | -22 | +55 | -24 | 0 | 9 | 123 | 0 | -42 | +240 | -48 | +52 |
|  | 2 | 363 | 15 | 58 | 0 | -17 | +60 | -23 | +1 | 15 | 125 | 0 | -42 | +242 | -48 | +53 |
|  | Both | 352 | 9 | 57 | 0 | -19 | +54 | -23 | 0 | 9 | 123 | 0 | -42 | +234 | -48 | +52 |
| U | Full | 174 | 8 | 30 | 0 | -8 | +28 | -12 | +1 | 8 | 48 | 1 | +2 | +111 | -16 | +22 |
|  | 1 | 136 | 4 | 23 | 0 | -7 | +10 | -10 | -1 | 4 | 37 | 0 | +2 | +89 | -11 | +17 |
|  | 2 | 135 | 4 | 23 | 0 | -8 | +12 | -10 | -1 | 4 | 34 | 0 | +1 | +84 | -12 | +14 |
|  | Both | 131 | 4 | 23 | 0 | -7 | +10 | -10 | -1 | 4 | 34 | 0 | 0 | +82 | -12 | +14 |
| All | Full | 1055 | 83 | 182 | 2 | -62 | +208 | -91 | +11 | 83 | 340 | 2 | -51 | +640 | -125 | +149 |
|  | 1 | 806 | 26 | 133 | 0 | -62 | +122 | -66 | +4 | 26 | 261 | 0 | -61 | +507 | -102 | +111 |
|  | 2 | 818 | 34 | 135 | 0 | -57 | +133 | -66 | +6 | 34 | 265 | 0 | -66 | +512 | -107 | +113 |
|  | Both | 790 | 26 | 131 | 0 | -60 | +121 | -66 | +3 | 26 | 257 | 0 | -63 | +495 | -103 | +108 |


## visibility-pieces

**Contributions by the two judgments.** Pool the panels. Each nonempty combination of pass 1 and pass 2 in [visibility-matrix](visibility.md#visibility-matrix) contributes one row. A question mark denotes at least one uncertain judgment in that pass. Read each block as in [visibility-break](visibility.md#visibility-break).

| 1 | 2 | Cues | With / Err. | With / g | With / Bad | With / All P | With / All Q | With / PP | With / QQ | Without / Err. | Without / g | Without / Bad | Without / All P | Without / All Q | Without / PP | Without / QQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YN | YN | 790 | 26 | 131 | 0 | -60 | +121 | -66 | +3 | 26 | 257 | 0 | -63 | +495 | -103 | +108 |
| YN | ? | 16 | 0 | 2 | 0 | -2 | +1 | 0 | +1 | 0 | 4 | 0 | +2 | +12 | +1 | +3 |
| NY | NY | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 1 | 1 | +1 | -2 | +1 | -1 |
| YY | YY | 12 | 10 | 3 | 0 | +4 | +5 | -1 | +2 | 10 | 4 | 0 | -1 | -3 | -2 | -1 |
| YY | ? | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NN | NN | 44 | 9 | 10 | 0 | +2 | +14 | -4 | +3 | 9 | 10 | 0 | +3 | +26 | -3 | +8 |
| NN | ? | 2 | 0 | 0 | 0 | 0 | +2 | 0 | 0 | 0 | 0 | 0 | 0 | +1 | 0 | 0 |
| ? | YN | 28 | 8 | 4 | 0 | +3 | +12 | 0 | +3 | 8 | 8 | 0 | -3 | +17 | -4 | +5 |
| ? | YY | 3 | 0 | 2 | 0 | -2 | +1 | -2 | +1 | 0 | 0 | 0 | 0 | +3 | 0 | 0 |
| ? | NN | 3 | 4 | 1 | 1 | -1 | -1 | -1 | -1 | 4 | 0 | 0 | +2 | +3 | 0 | 0 |
| ? | ? | 155 | 24 | 29 | 1 | -6 | +53 | -17 | -1 | 24 | 56 | 1 | +8 | +88 | -15 | +27 |


## visibility-mixture

**Is it enough to change the mix of questions?** Here we subtract 001 from the candidate. Within each panel and polarity, count ordinary gains $g$, the net overall $h$ and the net on gains $k$. The first block uses the observed grades on Both. The five minima permit any readmission and flag choices and can have different witnesses. The last column gives the smallest price per hit on gains that guarantees at least a tie with 001. Each finite value works at all higher prices. A dash means no price of at least one works.

| Candidate | Set | Clause | Both, fixed / g | Both, fixed / h | Both, fixed / k | Minima with readmission and flags / g | Minima with readmission and flags / h | Minima with readmission and flags / k | Minima with readmission and flags / k/g | Minima with readmission and flags / h+2k | $a_*$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | F | With | 29 | -4 | +8 | 26 | -28 | +1 | 1/52 | -26 | 29 |
|  |  | Without | 62 | -33 | +2 | 59 | -59 | -8 | -8/71 | -75 | — |
|  | S | With | 22 | +6 | +9 | 22 | -11 | +6 | 2/11 | +1 | 17/6 |
|  |  | Without | 38 | -18 | -1 | 37 | -31 | -5 | -5/41 | -41 | — |
|  | T | With | 57 | +7 | +14 | 52 | -23 | +13 | 13/71 | +3 | 36/13 |
|  |  | Without | 123 | -56 | +8 | 116 | -111 | -13 | -13/137 | -137 | — |
|  | U | With | 23 | -4 | +7 | 19 | -21 | -2 | -2/27 | -25 | — |
|  |  | Without | 34 | -26 | +1 | 33 | -45 | -4 | -2/19 | -53 | — |
| 101 | F | With | 29 | 0 | +10 | 26 | -11 | +8 | 8/53 | +5 | 19/8 |
|  |  | Without | 62 | +4 | +11 | 59 | -5 | +9 | 9/92 | +13 | 14/9 |
|  | S | With | 22 | +11 | +11 | 22 | +3 | +11 | 1/3 | +25 | 1 |
|  |  | Without | 38 | +6 | +5 | 37 | +2 | +4 | 2/27 | +10 | 1 |
|  | T | With | 57 | +37 | +21 | 52 | +14 | +16 | 2/9 | +46 | 1 |
|  |  | Without | 123 | +32 | +23 | 116 | +5 | +14 | 14/159 | +33 | 1 |
|  | U | With | 23 | +2 | +7 | 19 | -11 | +1 | 1/37 | -9 | 12 |
|  |  | Without | 34 | +16 | +9 | 33 | +6 | +9 | 1/6 | +24 | 1 |


## visibility-frequency

**Which decisions change with simulation?** Rows follow [visibility-tests](visibility.md#visibility-tests). $V$ gives the conditional variance in squared requests. Pass counts batches out of 64 that clear both checks with a newly estimated scale. With exact scales, $<$ counts strict successes out of 6,400,000 draws and $\leq$ includes ties. MC gives simultaneous Monte Carlo intervals. Strict bounds are deterministic (the joint probability bounds). All three intervals are percentages rounded outwards.

| ID | Set | Net | V | Pass | < | ≤ | Strict MC | Inclusive MC | Strict bounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | F | PP | 96.44 | 64 | 6399332 | 6399365 | [99.987,99.992] | [99.988,99.992] | [99.989,99.998] |
| 2 |  | QQ | 67.76 | 51 | 6100606 | 6108684 | [95.287,95.357] | [95.413,95.483] | [95.074,99.543] |
| 3 | S | PP | 38.27 | 64 | 6399635 | 6399659 | [99.992,99.996] | [99.993,99.996] | [99.994,99.999] |
| 4 |  | QQ | 34.92 | 64 | 6377586 | 6378565 | [99.639,99.660] | [99.655,99.675] | [99.623,99.958] |
| 5 | T | PP | 146.69 | 64 | 6399994 | 6399994 | [99.999,100.000] | [99.999,100.000] | [99.999,100.000] |
| 6 |  | QQ | 134.04 | 64 | 6398610 | 6398641 | [99.975,99.981] | [99.976,99.982] | [99.977,99.997] |
| 7 | U | PP | 47.22 | 64 | 6266644 | 6271026 | [97.892,97.940] | [97.961,98.008] | [97.669,99.805] |
| 8 |  | QQ | 36.03 | 0 | 4363120 | 4417068 | [68.096,68.251] | [68.940,69.093] | [53.129,87.241] |
| 9 | All | PP | 328.62 | 64 | 6400000 | 6400000 | [99.999,100.000] | [99.999,100.000] | [99.999,100.000] |
| 10 |  | QQ | 272.75 | 64 | 6400000 | 6400000 | [99.999,100.000] | [99.999,100.000] | [99.999,100.000] |
| 11 |  | 001−100 | 639.22 | 64 | 6399837 | 6399838 | [99.996,99.999] | [99.996,99.999] | [99.997,100.000] |
| 12 |  | 001−100, kept | 198.35 | 64 | 6336714 | 6337544 | [98.994,99.028] | [99.007,99.041] | [98.907,99.898] |
| 13 |  | 001−101 | 457.11 | 64 | 6399836 | 6399837 | [99.996,99.999] | [99.996,99.999] | [99.997,100.000] |
| 14 |  | 001−101, kept | 176.09 | 64 | 6400000 | 6400000 | [99.999,100.000] | [99.999,100.000] | [99.999,100.000] |
| 15 |  | 101−111 | 336.65 | 64 | 6400000 | 6400000 | [99.999,100.000] | [99.999,100.000] | [99.999,100.000] |


## visibility-edges

**A lower bound without simulated draws.** Each row lists two edges on the 15 comparisons of [visibility-frequency](visibility.md#visibility-frequency). At the Familiar QQ threshold $17/2$, event $E_i$ occurs when the absolute deviation exceeds $c_i$. Lower bounds on $\Pr(E_i\cap E_j)$ are in units of $10^{-12}$, rounded down. The 14 entries sum to 5,643,782,792 units.

| i | j | c<sub>i</sub> | c<sub>j</sub> | Lower | i | j | c<sub>i</sub> | c<sub>j</sub> | Lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9 | 28 | 52 | 407122624 | 8 | 10 | 17 | 48 | 116507520 |
| 2 | 10 | 23 | 48 | 279710048 | 9 | 12 | 52 | 41 | 741737931 |
| 3 | 9 | 18 | 52 | 103800140 | 10 | 12 | 48 | 41 | 337077164 |
| 4 | 10 | 17 | 48 | 96106921 | 11 | 12 | 73 | 41 | 447159727 |
| 5 | 9 | 35 | 52 | 597652664 | 12 | 14 | 41 | 38 | 863204220 |
| 6 | 10 | 33 | 48 | 668458982 | 13 | 14 | 62 | 38 | 759229309 |
| 7 | 9 | 20 | 52 | 121656647 | 15 | 11 | 53 | 73 | 104358895 |
