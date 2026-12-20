# Receipt switches, alternative pairings and weight choices

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Switches on the same receipt requests at Q.](#switch)
- [Transitions on common gains (Both).](#transitions)
- [Flag sensitivity.](#layout-ranges)
- [Across runs.](#trace-classes)
- [Which questions did each intervention recover?](#layout-grade)
- [Execution differences in the four selected calls.](#layout-drift)
- [One request that survives nine choices.](#menu-answers)
- [Additional receipts, signed levels in points.](#receipt-levels)
- [Additional receipts, paired changes in points.](#receipt-changes)
- [Stronger opponents in the repeat.](#opponents)
- [Which corrections survive the opposite actions?](#reversed-receipts)
- [Forward switches in both executions.](#reversed-menus)
- [Direction of the change on all original panels.](#reversed-paths)
- [How many forward switches would rematching give?](#rematching)
- [All successful integer settings on the receipt in menu-answers.](#integer-solutions)

## switch

**Switches on the same receipt requests at Q.** F/All gives forward switches (C alone at 96 sites, M alone at 384) over all requests where B fails and O succeeds at both widths in that execution. Rev. counts the opposite switch. Pairs counts receipt pairs with at least one forward switch. The repeat uses a larger batch on the same 1,488 requests. Both executions grade parsed amounts.

| Size | Total | Original / F/All | Original / Rev. | Original / Pairs | Repeat / F/All | Repeat / Rev. | Repeat / Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Fixed | 55/149 | 0 | 37 | 54/147 | 0 | 36 |
| 3B | Native | 37/127 | 0 | 27 | 36/124 | 0 | 27 |
| 7B | Fixed | 10/64 | 0 | 10 | 10/68 | 0 | 10 |
| 7B | Native | 12/65 | 0 | 10 | 13/66 | 0 | 11 |


## transitions

**Transitions on common gains (Both).** Each vector counts states at 384 for the indicated state at 96, in the same order. Pairs counts groups with forward switches. Signed counts use 1,488 requests. Runs I and II are original and repeat, paths F and N fixed and native. D and L grade amounts and strings.

| Size | Gr. | Run | Path | Both | Low state, each with four high counts / Neither | Low state, each with four high counts / C only | Low state, each with four high counts / M only | Low state, each with four high counts / Both win | Pairs | Signed change in count / Shared | Signed change in count / Exit | Signed change in count / Entry | Signed change in count / Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | I | F | 149 | 1/0/9/1 | 8/5/55/34 | 1/0/2/0 | 6/0/23/4 | 37 | +183 | +209 | +56 | +448 |
| 3B | D | I | N | 127 | 2/0/12/8 | 7/5/37/23 | 0/0/5/1 | 3/0/20/4 | 27 | +135 | +168 | +71 | +374 |
| 3B | D | II | F | 147 | 1/0/8/2 | 8/5/54/33 | 0/0/2/0 | 6/0/24/4 | 36 | +181 | +214 | +53 | +448 |
| 3B | D | II | N | 124 | 3/0/11/6 | 8/5/36/23 | 0/0/4/0 | 3/0/21/4 | 27 | +135 | +175 | +69 | +379 |
| 3B | L | I | F | 141 | 3/1/11/4 | 8/2/55/24 | 2/0/5/0 | 6/0/17/3 | 36 | +167 | +189 | +60 | +416 |
| 3B | L | I | N | 117 | 4/0/14/7 | 6/3/37/17 | 1/0/3/0 | 2/0/20/3 | 26 | +130 | +164 | +74 | +368 |
| 3B | L | II | F | 139 | 4/0/9/5 | 8/2/56/24 | 2/0/5/0 | 4/0/17/3 | 37 | +168 | +188 | +58 | +414 |
| 3B | L | II | N | 117 | 5/0/12/6 | 6/3/37/19 | 1/0/3/0 | 2/0/20/3 | 25 | +130 | +170 | +74 | +374 |
| 7B | D | I | F | 64 | 2/0/1/0 | 12/14/10/9 | 1/0/1/0 | 6/0/8/0 | 10 | +49 | +271 | -26 | +294 |
| 7B | D | I | N | 65 | 4/2/0/0 | 13/15/12/8 | 0/0/0/0 | 3/0/7/1 | 10 | +50 | +306 | -22 | +334 |
| 7B | D | II | F | 68 | 1/0/2/0 | 16/13/10/9 | 1/0/2/0 | 6/0/8/0 | 10 | +54 | +270 | -24 | +300 |
| 7B | D | II | N | 66 | 3/2/0/0 | 14/14/13/9 | 0/0/0/0 | 5/0/6/0 | 11 | +53 | +304 | -18 | +339 |
| 7B | L | I | F | 72 | 3/1/5/1 | 17/14/9/6 | 0/0/5/0 | 5/0/6/0 | 9 | +51 | +186 | -29 | +208 |
| 7B | L | I | N | 69 | 4/0/5/1 | 16/13/12/6 | 0/0/4/0 | 3/1/4/0 | 12 | +54 | +170 | -30 | +194 |
| 7B | L | II | F | 74 | 2/0/6/1 | 20/12/10/6 | 0/0/4/0 | 6/0/6/1 | 10 | +58 | +181 | -27 | +212 |
| 7B | L | II | N | 69 | 6/0/5/2 | 16/12/13/5 | 0/0/3/0 | 2/1/3/1 | 13 | +54 | +167 | -24 | +197 |


## layout-ranges

**Flag sensitivity.** Flag counts requests with a cap or tie (I first step, II any step). Each range is sharp for its preceding count. Both counts common gains. Net subtracts reverse switches from forward.

| Size | Gr. | Run | Path | Flag | Both | Range | Fwd. | Range | Rev. | Range | Net | Range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | I | F | 202 | 149 | [136,159] | 55 | [47,60] | 0 | [0,0] | 55 | [47,60] |
| 3B | D | I | N | 186 | 127 | [116,134] | 37 | [30,42] | 0 | [0,0] | 37 | [30,42] |
| 3B | D | II | F | 546 | 147 | [123,187] | 54 | [40,60] | 0 | [0,1] | 54 | [39,60] |
| 3B | D | II | N | 524 | 124 | [106,153] | 36 | [24,44] | 0 | [0,3] | 36 | [21,44] |
| 3B | L | I | F | 202 | 141 | [130,151] | 55 | [47,60] | 0 | [0,0] | 55 | [47,60] |
| 3B | L | I | N | 186 | 117 | [109,123] | 37 | [33,43] | 0 | [0,0] | 37 | [33,43] |
| 3B | L | II | F | 546 | 139 | [115,180] | 56 | [38,61] | 0 | [0,1] | 56 | [37,61] |
| 3B | L | II | N | 524 | 117 | [97,144] | 37 | [25,45] | 0 | [0,1] | 37 | [24,45] |
| 7B | D | I | F | 187 | 64 | [60,69] | 10 | [10,10] | 0 | [0,1] | 10 | [9,10] |
| 7B | D | I | N | 209 | 65 | [60,78] | 12 | [10,14] | 0 | [0,1] | 12 | [9,14] |
| 7B | D | II | F | 735 | 68 | [31,128] | 10 | [5,25] | 0 | [0,2] | 10 | [3,25] |
| 7B | D | II | N | 766 | 66 | [45,124] | 13 | [5,31] | 0 | [0,4] | 13 | [1,31] |
| 7B | L | I | F | 187 | 72 | [71,76] | 9 | [9,10] | 0 | [0,0] | 9 | [9,10] |
| 7B | L | I | N | 209 | 69 | [65,75] | 12 | [12,12] | 0 | [0,0] | 12 | [12,12] |
| 7B | L | II | F | 735 | 74 | [44,129] | 10 | [4,20] | 0 | [0,0] | 10 | [4,20] |
| 7B | L | II | N | 766 | 69 | [51,117] | 13 | [8,22] | 0 | [0,1] | 13 | [7,22] |


## trace-classes

**Across runs.** Forward switches/common gains after each restriction. No reverse switches survive.

| Size | Gr. | Path | Joint | Clear | Within | Across | Aligned | Right | Two | IDs | Amounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | F | 51/142 | 35/89 | 6/13 | 5/12 | 5/12 | 5/12 | 4/7 | 4/7 | 4/7 |
| 3B | D | N | 34/121 | 22/79 | 1/11 | 1/11 | 1/10 | 1/10 | 0/5 | 0/5 | 0/4 |
| 3B | L | F | 51/133 | 32/83 | 4/10 | 3/9 | 3/9 | 3/9 | 3/5 | 3/5 | 3/5 |
| 3B | L | N | 33/112 | 22/73 | 0/9 | 0/9 | 0/8 | 0/8 | 0/5 | 0/5 | 0/4 |
| 7B | D | F | 9/64 | 5/23 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/0 |
| 7B | D | N | 12/63 | 5/26 | 0/3 | 0/3 | 0/2 | 0/2 | 0/2 | 0/2 | 0/0 |
| 7B | L | F | 8/68 | 4/30 | 0/9 | 0/9 | 0/8 | 0/8 | 0/7 | 0/7 | 0/0 |
| 7B | L | N | 10/63 | 7/27 | 0/5 | 0/5 | 0/3 | 0/3 | 0/2 | 0/2 | 0/0 |


## layout-grade

**Which questions did each intervention recover?** All is the M minus C success count over 1,488 requests. Loss and Gain compare O with B. Pairs counts groups with gains. The next four columns split gains by isolated successes, with $D$ the M-only minus C-only count. First and Any free capped calls and ties at the indicated steps. F1 and N1 use 96 sites, 4 is the common 384-site endpoint.

| Size | Gr. | Run | K | All | Loss | Gain | Pairs | None | C | M | Both | D | First | Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | I | F1 | -300 | 26 | 487 | 128 | 61 | 321 | 13 | 92 | -308 | [-320,-274] | — |
| 3B | D | I | N1 | -211 | 28 | 431 | 119 | 75 | 256 | 22 | 78 | -234 | [-249,-216] | — |
| 3B | D | I | 4 | +438 | 41 | 380 | 152 | 58 | 26 | 166 | 130 | +140 | [129,150] | — |
| 3B | D | II | F1 | -299 | 23 | 493 | 128 | 63 | 324 | 12 | 94 | -312 | [-321,-276] | [-350,-209] |
| 3B | D | II | N1 | -217 | 28 | 435 | 120 | 75 | 261 | 18 | 81 | -243 | [-251,-219] | [-279,-155] |
| 3B | D | II | 4 | +431 | 42 | 379 | 150 | 60 | 26 | 162 | 131 | +136 | [127,142] | [100,155] |
| 3B | L | I | F1 | -247 | 27 | 463 | 126 | 80 | 291 | 20 | 72 | -271 | [-280,-239] | — |
| 3B | L | I | N1 | -181 | 24 | 415 | 117 | 86 | 242 | 19 | 68 | -223 | [-239,-208] | — |
| 3B | L | I | 4 | +450 | 43 | 366 | 149 | 63 | 21 | 166 | 116 | +145 | [136,155] | — |
| 3B | L | II | F1 | -245 | 24 | 465 | 125 | 81 | 292 | 21 | 71 | -271 | [-279,-238] | [-309,-179] |
| 3B | L | II | N1 | -190 | 25 | 418 | 119 | 85 | 248 | 17 | 68 | -231 | [-239,-210] | [-270,-154] |
| 3B | L | II | 4 | +444 | 45 | 364 | 146 | 63 | 21 | 164 | 116 | +143 | [135,147] | [105,164] |
| 7B | D | I | F1 | -319 | 40 | 456 | 152 | 42 | 328 | 14 | 72 | -314 | [-317,-291] | — |
| 7B | D | I | N1 | -347 | 27 | 517 | 155 | 48 | 366 | 12 | 91 | -354 | [-365,-326] | — |
| 7B | D | I | 4 | +143 | 68 | 183 | 109 | 46 | 67 | 47 | 23 | -20 | [-28,-8] | — |
| 7B | D | II | F1 | -321 | 42 | 460 | 153 | 42 | 330 | 15 | 73 | -315 | [-321,-297] | [-358,-209] |
| 7B | D | II | N1 | -347 | 28 | 515 | 154 | 47 | 366 | 12 | 90 | -354 | [-364,-330] | [-403,-214] |
| 7B | D | II | 4 | +144 | 71 | 184 | 108 | 50 | 63 | 48 | 23 | -15 | [-28,-7] | [-65,51] |
| 7B | L | I | F1 | -233 | 37 | 422 | 143 | 93 | 257 | 30 | 42 | -227 | [-232,-209] | — |
| 7B | L | I | N1 | -185 | 33 | 443 | 139 | 113 | 248 | 35 | 47 | -213 | [-221,-192] | — |
| 7B | L | I | 4 | +122 | 72 | 178 | 113 | 49 | 65 | 46 | 18 | -19 | [-24,-15] | — |
| 7B | L | II | F1 | -229 | 34 | 425 | 144 | 91 | 257 | 32 | 45 | -225 | [-232,-211] | [-273,-141] |
| 7B | L | II | N1 | -179 | 32 | 430 | 138 | 115 | 240 | 30 | 45 | -210 | [-220,-193] | [-274,-111] |
| 7B | L | II | 4 | +128 | 73 | 185 | 117 | 56 | 61 | 48 | 20 | -13 | [-19,-10] | [-71,44] |


## layout-drift

**Execution differences in the four selected calls.** Each row compares 5,952 calls at one width and total. Either counts caps or the widest available tie flag in each run. Changes count different decoded texts or different binary grades (D, L) when moving from I to II.

| Size | K | I / Cap | I / First | I / Either | II / Cap | II / First | II / Any | II / Either | Changes / Text | Changes / D | Changes / L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | F1 | 22 | 119 | 141 | 22 | 108 | 469 | 487 | 293 | 48 | 47 |
| 3B | N1 | 2 | 118 | 120 | 2 | 117 | 451 | 453 | 240 | 50 | 49 |
| 3B | 4 | 1 | 86 | 86 | 1 | 84 | 231 | 231 | 109 | 51 | 50 |
| 7B | F1 | 0 | 108 | 108 | 0 | 97 | 533 | 533 | 264 | 28 | 42 |
| 7B | N1 | 0 | 133 | 133 | 0 | 125 | 602 | 602 | 321 | 41 | 80 |
| 7B | 4 | 0 | 97 | 97 | 0 | 83 | 549 | 549 | 232 | 31 | 84 |


## menu-answers

**One request that survives nine choices.** The selected action (Pick) gives slot 1 a share of $14/16$. For other columns $a_i$ gives slot $i$ a share of $a/16$. Code 0 gives the other amount. Codes 1 and 2 give the requested amount, but only 1 matches its string. The last columns count successes among the nine actions. Both O calls give 1.

| K | Family | B | Pick | $10_0$ | $10_1$ | $12_0$ | $12_1$ | $14_0$ | $15_0$ | $15_1$ | D | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | M | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 96 | C | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 1 |
| 384 | M | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 3 | 3 |
| 384 | C | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## receipt-levels

**Additional receipts, signed levels in points.** Both $A$ and $H$ divide by 1,488. Other total is the part of $H$ where B gives the partner's amount alone. The two parts sum to $H$ before rounding. The nominal simultaneous 95% limits here and below use one family of 72 estimates per grade on 186 pairs.

| Size | Gr. | Run | K | Overall A | On gains H | Other total | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | I | F1 | -20.16 [-27.24,-13.08] | -20.70 [-26.68,-14.71] | -4.30 [-7.17,-1.43] | -16.40 [-22.11,-10.69] |
| 3B | D | I | N1 | -14.18 [-20.90,-7.46] | -15.73 [-21.08,-10.37] | -3.02 [-5.38,-0.67] | -12.70 [-17.63,-7.77] |
| 3B | D | I | 4 | 29.44 [23.76,35.11] | 9.41 [6.25,12.57] | 8.47 [5.69,11.25] | 0.94 [-0.74,2.62] |
| 3B | D | II | F1 | -20.09 [-27.16,-13.03] | -20.97 [-26.96,-14.97] | -3.90 [-6.69,-1.11] | -17.07 [-22.76,-11.38] |
| 3B | D | II | N1 | -14.58 [-21.32,-7.85] | -16.33 [-21.66,-11.00] | -3.16 [-5.64,-0.68] | -13.17 [-18.06,-8.29] |
| 3B | D | II | 4 | 28.97 [23.22,34.71] | 9.14 [6.01,12.27] | 8.33 [5.52,11.15] | 0.81 [-0.79,2.41] |
| 3B | L | I | F1 | -16.60 [-23.56,-9.64] | -18.21 [-24.10,-12.33] | -3.56 [-6.25,-0.87] | -14.65 [-20.20,-9.10] |
| 3B | L | I | N1 | -12.16 [-18.82,-5.51] | -14.99 [-20.31,-9.66] | -2.96 [-5.34,-0.58] | -12.03 [-16.86,-7.19] |
| 3B | L | I | 4 | 30.24 [24.31,36.18] | 9.74 [6.50,12.99] | 7.80 [5.08,10.52] | 1.95 [0.10,3.80] |
| 3B | L | II | F1 | -16.47 [-23.39,-9.54] | -18.21 [-24.05,-12.38] | -3.16 [-5.75,-0.56] | -15.05 [-20.55,-9.56] |
| 3B | L | II | N1 | -12.77 [-19.55,-5.98] | -15.52 [-20.88,-10.17] | -3.02 [-5.52,-0.53] | -12.50 [-17.33,-7.67] |
| 3B | L | II | 4 | 29.84 [23.84,35.84] | 9.61 [6.27,12.95] | 7.66 [4.94,10.39] | 1.95 [-0.04,3.94] |
| 7B | D | I | F1 | -21.44 [-27.95,-14.92] | -21.10 [-26.37,-15.83] | -2.15 [-3.56,-0.74] | -18.95 [-24.06,-13.85] |
| 7B | D | I | N1 | -23.32 [-29.92,-16.72] | -23.79 [-29.63,-17.95] | -2.08 [-3.55,-0.62] | -21.71 [-27.47,-15.94] |
| 7B | D | I | 4 | 9.61 [5.46,13.76] | -1.34 [-3.54,0.85] | 0.60 [-0.64,1.85] | -1.95 [-3.87,-0.03] |
| 7B | D | II | F1 | -21.57 [-28.12,-15.02] | -21.17 [-26.45,-15.89] | -2.28 [-3.68,-0.88] | -18.88 [-23.98,-13.79] |
| 7B | D | II | N1 | -23.32 [-29.87,-16.77] | -23.79 [-29.67,-17.91] | -2.28 [-3.78,-0.79] | -21.51 [-27.30,-15.71] |
| 7B | D | II | 4 | 9.68 [5.54,13.82] | -1.01 [-3.20,1.19] | 0.67 [-0.59,1.93] | -1.68 [-3.59,0.23] |
| 7B | L | I | F1 | -15.66 [-21.80,-9.51] | -15.26 [-20.19,-10.32] | -0.74 [-1.75,0.27] | -14.52 [-19.24,-9.79] |
| 7B | L | I | N1 | -12.43 [-18.49,-6.38] | -14.31 [-19.26,-9.37] | -0.81 [-1.74,0.13] | -13.51 [-18.38,-8.64] |
| 7B | L | I | 4 | 8.20 [3.14,13.26] | -1.28 [-3.61,1.06] | 0.07 [-0.64,0.78] | -1.34 [-3.61,0.92] |
| 7B | L | II | F1 | -15.39 [-21.65,-9.13] | -15.12 [-20.11,-10.14] | -0.87 [-1.92,0.18] | -14.25 [-18.98,-9.51] |
| 7B | L | II | N1 | -12.03 [-18.21,-5.85] | -14.11 [-19.00,-9.23] | -0.87 [-1.88,0.13] | -13.24 [-17.98,-8.50] |
| 7B | L | II | 4 | 8.60 [3.63,13.57] | -0.87 [-3.22,1.47] | 0.27 [-0.47,1.01] | -1.14 [-3.44,1.16] |


## receipt-changes

**Additional receipts, paired changes in points.** Subtract each low estimate from the corresponding shared high estimate. The last column gives forward minus reverse switches on common gains per hundred requests. A direct switch contributes twice its sign to the count underlying $\Delta H$.

| Size | Gr. | Run | Path | Δ A | Δ H | Net switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | I | F | 49.60 [40.30,58.90] | 30.11 [22.71,37.51] | 3.70 [1.82,5.57] |
| 3B | D | I | N | 43.62 [34.79,52.44] | 25.13 [18.50,31.77] | 2.49 [1.00,3.98] |
| 3B | D | II | F | 49.06 [39.66,58.46] | 30.11 [22.80,37.42] | 3.63 [1.78,5.48] |
| 3B | D | II | N | 43.55 [34.63,52.47] | 25.47 [18.93,32.01] | 2.42 [0.97,3.87] |
| 3B | L | I | F | 46.84 [37.49,56.19] | 27.96 [20.53,35.38] | 3.70 [1.70,5.69] |
| 3B | L | I | N | 42.41 [33.45,51.37] | 24.73 [18.04,31.42] | 2.49 [0.89,4.08] |
| 3B | L | II | F | 46.30 [36.92,55.68] | 27.82 [20.40,35.24] | 3.76 [1.72,5.81] |
| 3B | L | II | N | 42.61 [33.50,51.72] | 25.13 [18.40,31.87] | 2.49 [0.81,4.17] |
| 7B | D | I | F | 31.05 [23.25,38.85] | 19.76 [13.90,25.62] | 0.67 [0.02,1.32] |
| 7B | D | I | N | 32.93 [25.00,40.86] | 22.45 [16.08,28.81] | 0.81 [-0.02,1.63] |
| 7B | D | II | F | 31.25 [23.49,39.01] | 20.16 [14.33,25.99] | 0.67 [0.02,1.32] |
| 7B | D | II | N | 33.00 [25.26,40.74] | 22.78 [16.40,29.16] | 0.87 [0.02,1.72] |
| 7B | L | I | F | 23.86 [16.47,31.24] | 13.98 [8.65,19.31] | 0.60 [-0.02,1.23] |
| 7B | L | I | N | 20.63 [13.16,28.10] | 13.04 [7.56,18.52] | 0.81 [0.09,1.52] |
| 7B | L | II | F | 23.99 [16.37,31.61] | 14.25 [8.76,19.74] | 0.67 [0.01,1.33] |
| 7B | L | II | N | 20.63 [13.15,28.12] | 13.24 [7.78,18.69] | 0.87 [0.13,1.62] |


## opponents

**Stronger opponents in the repeat.** Entries count requests/pairs out of 1,488/186. Both counts common gains. Fwd. tests the selected winner, Best maximizes both sides. Two and Amounts keep the cumulative filters of [trace-classes](switches.md#trace-classes), including Clear on all 16 calls even in Observed rows. All reverse counts are zero. Forced allows every flagged grade to change.

| Size | Gr. | Path | Set | Rule | Repeat only / Both | Repeat only / Fwd. | Repeat only / Best | Also in original / Both | Also in original / Fwd. | Also in original / Two | Also in original / Amounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | F | 2 | Observed | 147/78 | 54/36 | 54/36 | 142/75 | 51/34 | 4/4 | 4/4 |
| 3B | D | F | 2 | Forced | 123/76 | 40/30 | 40/30 | 114/72 | 35/27 | 4/4 | 4/4 |
| 3B | D | F | 3 | Observed | 147/78 | 52/35 | 52/35 | 142/75 | 50/34 | 4/4 | 4/4 |
| 3B | D | F | 3 | Forced | 123/76 | 33/25 | 33/25 | 114/72 | 30/24 | 3/3 | 3/3 |
| 3B | D | F | 9 | Observed | 147/78 | 9/8 | 11/10 | 142/75 | 8/7 | 2/2 | 2/2 |
| 3B | D | F | 9 | Forced | 123/76 | 3/3 | 5/5 | 114/72 | 2/2 | 1/1 | 1/1 |
| 3B | D | N | 2 | Observed | 124/67 | 36/27 | 36/27 | 121/66 | 34/25 | 0/0 | 0/0 |
| 3B | D | N | 2 | Forced | 106/65 | 24/19 | 24/19 | 101/61 | 22/17 | 0/0 | 0/0 |
| 3B | D | N | 3 | Observed | 124/67 | 35/26 | 35/26 | 121/66 | 33/24 | 0/0 | 0/0 |
| 3B | D | N | 3 | Forced | 106/65 | 21/17 | 21/17 | 101/61 | 20/16 | 0/0 | 0/0 |
| 3B | D | N | 9 | Observed | 124/67 | 3/3 | 4/4 | 121/66 | 3/3 | 0/0 | 0/0 |
| 3B | D | N | 9 | Forced | 106/65 | 0/0 | 0/0 | 101/61 | 0/0 | 0/0 | 0/0 |
| 3B | L | F | 2 | Observed | 139/74 | 56/37 | 56/37 | 133/71 | 51/34 | 3/3 | 3/3 |
| 3B | L | F | 2 | Forced | 115/71 | 38/29 | 38/29 | 106/67 | 32/25 | 3/3 | 3/3 |
| 3B | L | F | 3 | Observed | 139/74 | 54/36 | 54/36 | 133/71 | 50/34 | 3/3 | 3/3 |
| 3B | L | F | 3 | Forced | 115/71 | 32/24 | 32/24 | 106/67 | 28/22 | 3/3 | 3/3 |
| 3B | L | F | 9 | Observed | 139/74 | 8/8 | 11/11 | 133/71 | 7/7 | 1/1 | 1/1 |
| 3B | L | F | 9 | Forced | 115/71 | 4/4 | 6/6 | 106/67 | 3/3 | 1/1 | 1/1 |
| 3B | L | N | 2 | Observed | 117/65 | 37/25 | 37/25 | 112/62 | 33/23 | 0/0 | 0/0 |
| 3B | L | N | 2 | Forced | 97/61 | 25/19 | 25/19 | 93/59 | 22/18 | 0/0 | 0/0 |
| 3B | L | N | 3 | Observed | 117/65 | 36/24 | 36/24 | 112/62 | 32/22 | 0/0 | 0/0 |
| 3B | L | N | 3 | Forced | 97/61 | 22/17 | 22/17 | 93/59 | 20/17 | 0/0 | 0/0 |
| 3B | L | N | 9 | Observed | 117/65 | 3/3 | 6/6 | 112/62 | 3/3 | 0/0 | 0/0 |
| 3B | L | N | 9 | Forced | 97/61 | 1/1 | 1/1 | 93/59 | 1/1 | 0/0 | 0/0 |
| 7B | D | F | 2 | Observed | 68/52 | 10/10 | 10/10 | 64/48 | 9/9 | 0/0 | 0/0 |
| 7B | D | F | 2 | Forced | 31/27 | 5/5 | 5/5 | 30/26 | 5/5 | 0/0 | 0/0 |
| 7B | D | F | 3 | Observed | 68/52 | 10/10 | 11/11 | 64/48 | 9/9 | 0/0 | 0/0 |
| 7B | D | F | 3 | Forced | 31/27 | 4/4 | 5/5 | 30/26 | 4/4 | 0/0 | 0/0 |
| 7B | D | F | 9 | Observed | 68/52 | 3/3 | 6/6 | 64/48 | 3/3 | 0/0 | 0/0 |
| 7B | D | F | 9 | Forced | 31/27 | 0/0 | 0/0 | 30/26 | 0/0 | 0/0 | 0/0 |
| 7B | D | N | 2 | Observed | 66/49 | 13/11 | 13/11 | 63/46 | 12/10 | 0/0 | 0/0 |
| 7B | D | N | 2 | Forced | 45/36 | 5/5 | 5/5 | 41/34 | 5/5 | 0/0 | 0/0 |
| 7B | D | N | 3 | Observed | 66/49 | 13/11 | 14/12 | 63/46 | 12/10 | 0/0 | 0/0 |
| 7B | D | N | 3 | Forced | 45/36 | 4/4 | 5/5 | 41/34 | 4/4 | 0/0 | 0/0 |
| 7B | D | N | 9 | Observed | 66/49 | 3/3 | 5/5 | 63/46 | 3/3 | 0/0 | 0/0 |
| 7B | D | N | 9 | Forced | 45/36 | 1/1 | 1/1 | 41/34 | 1/1 | 0/0 | 0/0 |
| 7B | L | F | 2 | Observed | 74/55 | 10/10 | 10/10 | 68/51 | 8/8 | 0/0 | 0/0 |
| 7B | L | F | 2 | Forced | 44/36 | 4/4 | 4/4 | 42/34 | 4/4 | 0/0 | 0/0 |
| 7B | L | F | 3 | Observed | 74/55 | 9/9 | 9/9 | 68/51 | 7/7 | 0/0 | 0/0 |
| 7B | L | F | 3 | Forced | 44/36 | 4/4 | 4/4 | 42/34 | 4/4 | 0/0 | 0/0 |
| 7B | L | F | 9 | Observed | 74/55 | 2/2 | 6/6 | 68/51 | 2/2 | 0/0 | 0/0 |
| 7B | L | F | 9 | Forced | 44/36 | 0/0 | 1/1 | 42/34 | 0/0 | 0/0 | 0/0 |
| 7B | L | N | 2 | Observed | 69/54 | 13/13 | 13/13 | 63/50 | 10/10 | 0/0 | 0/0 |
| 7B | L | N | 2 | Forced | 51/39 | 8/8 | 8/8 | 44/35 | 7/7 | 0/0 | 0/0 |
| 7B | L | N | 3 | Observed | 69/54 | 10/10 | 10/10 | 63/50 | 8/8 | 0/0 | 0/0 |
| 7B | L | N | 3 | Forced | 51/39 | 7/7 | 7/7 | 44/35 | 7/7 | 0/0 | 0/0 |
| 7B | L | N | 9 | Observed | 69/54 | 3/3 | 5/5 | 63/50 | 3/3 | 0/0 | 0/0 |
| 7B | L | N | 9 | Forced | 51/39 | 1/1 | 1/1 | 44/35 | 1/1 | 0/0 | 0/0 |


## reversed-receipts

**Which corrections survive the opposite actions?** Original 1,488 requests on 186 additional receipt pairs, fixed total. Grade D uses amounts and L strings. The signed count $D$ at 384 subtracts C only from M only. Common counts gains at both widths. Pairs counts receipt pairs with forward switches. Range bounds forward switches under first-step ties and caps. Observed reverse counts are zero. Net gives the change in signed count, split into $S$ and $E$.

| Size | Gr. | Rule | 384 sites / Gains | 384 sites / M only | 384 sites / C only | 384 sites / Both | 384 sites / Neither | 384 sites / D | Switches at 96 and 384 / Common | Switches at 96 and 384 / Fwd. | Switches at 96 and 384 / Pairs | Switches at 96 and 384 / Range | High minus low / Net | High minus low / S | High minus low / E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | Base | 380 | 166 | 26 | 130 | 58 | +140 | 149 | 55 | 37 | [47,60] | 448 | 183 | 265 |
|  |  | Joint | 372 | 164 | 26 | 127 | 55 | +138 | 148 | 55 | 37 | [47,60] | 446 | 183 | 263 |
|  |  | All | 291 | 119 | 21 | 103 | 48 | +98 | 123 | 54 | 37 | [45,58] | 402 | 161 | 241 |
| 3B | L | Base | 366 | 166 | 21 | 116 | 63 | +145 | 141 | 55 | 36 | [47,60] | 416 | 167 | 249 |
|  |  | Joint | 359 | 164 | 21 | 114 | 60 | +143 | 140 | 55 | 36 | [47,60] | 414 | 167 | 247 |
|  |  | All | 285 | 121 | 17 | 91 | 56 | +104 | 119 | 54 | 36 | [44,58] | 367 | 149 | 218 |
| 7B | D | Base | 183 | 47 | 67 | 23 | 46 | -20 | 64 | 10 | 10 | [10,10] | 294 | 49 | 245 |
|  |  | Joint | 176 | 45 | 64 | 22 | 45 | -19 | 64 | 10 | 10 | [9,10] | 295 | 49 | 246 |
|  |  | All | 156 | 36 | 55 | 22 | 43 | -19 | 55 | 9 | 9 | [7,9] | 288 | 43 | 245 |
| 7B | L | Base | 178 | 46 | 65 | 18 | 49 | -19 | 72 | 9 | 9 | [9,10] | 208 | 51 | 157 |
|  |  | Joint | 165 | 43 | 59 | 15 | 48 | -16 | 68 | 8 | 8 | [8,8] | 211 | 47 | 164 |
|  |  | All | 139 | 28 | 51 | 15 | 45 | -23 | 54 | 8 | 8 | [8,8] | 203 | 43 | 160 |


## reversed-menus

**Forward switches in both executions.** Each cell gives requests/pairs. Forced requires all necessary calls clear under the flags of each run. D$\cap$L requires both grades on the same request. The original uses Seven for the last three comparisons. No observed reverse switch recurs. Freeing flags allows one reverse switch on 7B native by amount through Opposed and none under Full.

| Size | Total | Grade | Base / Obs. | Base / Forced | Seven / Obs. | Seven / Forced | Opposed / Obs. | Opposed / Forced | Full / Obs. | Full / Forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Fixed | D | 51/34 | 35/27 | 50/34 | 30/24 | 19/14 | 3/2 | 8/7 | 2/2 |
|  |  | L | 51/34 | 32/25 | 50/34 | 27/22 | 21/16 | 2/2 | 7/7 | 2/2 |
|  |  | D∩L | 42/30 | 28/23 | 41/30 | 24/20 | 16/12 | 1/1 | 5/5 | 1/1 |
| 3B | Native | D | 34/25 | 22/17 | 33/24 | 19/15 | 10/8 | 2/2 | 3/3 | 0/0 |
|  |  | L | 33/23 | 22/18 | 32/22 | 19/16 | 12/9 | 4/4 | 3/3 | 1/1 |
|  |  | D∩L | 27/21 | 18/14 | 26/20 | 15/12 | 8/6 | 2/2 | 1/1 | 0/0 |
| 7B | Fixed | D | 9/9 | 5/5 | 9/9 | 3/3 | 5/5 | 0/0 | 3/3 | 0/0 |
|  |  | L | 8/8 | 4/4 | 7/7 | 3/3 | 3/3 | 0/0 | 2/2 | 0/0 |
|  |  | D∩L | 2/2 | 2/2 | 2/2 | 1/1 | 2/2 | 0/0 | 2/2 | 0/0 |
| 7B | Native | D | 12/10 | 5/5 | 11/10 | 3/3 | 5/5 | 0/0 | 3/3 | 0/0 |
|  |  | L | 10/10 | 7/7 | 8/8 | 7/7 | 5/5 | 0/0 | 3/3 | 0/0 |
|  |  | D∩L | 3/3 | 3/3 | 2/2 | 2/2 | 2/2 | 0/0 | 2/2 | 0/0 |


## reversed-paths

**Direction of the change on all original panels.** Counts out of 16 paths. D uses default grading and L literal. Positive uses point estimates. Lower requires a positive lower limit using the group standard error in Section F.3 in one family of $16\times3\times3=144$ comparisons per grade, with critical values 3.3713 and 3.3779. This family differs from [changes](overview.md#changes). Flags counts changes that stay positive after freeing all first-step ties and caps. These checks are retrospective. The limits do not test differences between restrictions.

| Grade | Rule | Δ H / Positive | Δ H / Lower | Common S / Positive | Common S / Lower | In/out E / Positive | In/out E / Lower | Δ H / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | Base | 16 | 16 | 16 | 9 | 16 | 10 | 16 |
|  | Joint | 16 | 15 | 16 | 9 | 16 | 11 | 16 |
|  | All | 16 | 12 | 16 | 8 | 16 | 11 | 16 |
| L | Base | 16 | 10 | 14 | 9 | 16 | 5 | 16 |
|  | Joint | 16 | 9 | 16 | 9 | 16 | 6 | 16 |
|  | All | 16 | 6 | 16 | 8 | 16 | 6 | 16 |


## rematching

**How many forward switches would rematching give?** At 96 and 384 sites, $n$ counts common gains. F/R gives observed forward and reverse switches. Fix counts the observed forward switches in pairs whose forward count is constant given both common-gain margins. Net range uses those margins for forward minus reverse. The next four columns give mean forward counts over all permutations of high outcomes in the indicated blocks. Pool ignores pairs. Pair respects them. The last three columns compare the low C-only group with all other common gains. They give differences in high success rates for M alone, both controls and M including joint successes. A dash marks an empty comparison group. Train and Repeat use the additional receipts in runs I and II. Other rows use I. D and L grade by the default and literal rules. F and N use fixed and native totals.

| Panel | Size | Gr. | Tot. | Common gains / n | Common gains / F/R | Common gains / Fix | Common gains / Net range | All requests / Pool | All requests / Pair | Common only / Pool | Common only / Pair | High M gap (points) / Alone | High M gap (points) / Both | High M gap (points) / Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo | 3B | D | F | 96 | 16/0 | 14 | [16,17] | 9.71 | 10.62 | 18.49 | 16.25 | -13.5 | -4.5 | -17.9 |
|  |  | D | N | 102 | 15/1 | 14 | [14,15] | 8.82 | 7.50 | 17.36 | 15.50 | -13.3 | +2.4 | -10.9 |
|  |  | L | F | 96 | 16/0 | 14 | [16,17] | 9.71 | 10.62 | 18.49 | 16.25 | -13.5 | -4.5 | -17.9 |
|  |  | L | N | 102 | 15/1 | 14 | [14,15] | 8.82 | 7.50 | 17.36 | 15.50 | -13.3 | +2.4 | -10.9 |
|  | 7B | D | F | 43 | 5/1 | 5 | [4,4] | 4.10 | 4.25 | 6.70 | 5.00 | -23.9 | +24.5 | +0.7 |
|  |  | D | N | 36 | 2/0 | 2 | [2,2] | 4.00 | 3.75 | 4.50 | 2.00 | -50.0 | +43.3 | -6.7 |
|  |  | L | F | 43 | 5/1 | 5 | [4,4] | 4.10 | 4.25 | 6.70 | 5.00 | -23.9 | +24.5 | +0.7 |
|  |  | L | N | 36 | 2/0 | 2 | [2,2] | 4.00 | 3.75 | 4.50 | 2.00 | -50.0 | +43.3 | -6.7 |
| Test | 3B | D | F | 31 | 8/0 | 8 | [8,8] | 5.62 | 7.62 | 9.87 | 8.00 | -24.4 | +32.8 | +8.4 |
|  |  | D | N | 27 | 9/0 | 9 | [9,9] | 5.12 | 6.62 | 9.44 | 9.00 | -6.7 | +23.3 | +16.7 |
|  |  | L | F | 32 | 9/0 | 9 | [9,9] | 5.82 | 7.00 | 10.69 | 9.00 | -21.4 | +17.5 | -4.0 |
|  |  | L | N | 28 | 9/0 | 9 | [9,9] | 5.01 | 6.62 | 9.00 | 9.00 | 0.0 | +14.3 | +14.3 |
|  | 7B | D | F | 8 | 3/0 | 3 | [3,3] | 1.42 | 2.38 | 3.00 | 3.00 | 0.0 | -33.3 | -33.3 |
|  |  | D | N | 8 | 3/0 | 3 | [3,3] | 1.64 | 2.50 | 3.00 | 3.00 | — | — | — |
|  |  | L | F | 10 | 3/0 | 3 | [3,3] | 0.92 | 2.12 | 2.00 | 3.00 | +40.0 | 0.0 | +40.0 |
|  |  | L | N | 8 | 3/0 | 3 | [3,3] | 0.95 | 2.00 | 1.88 | 3.00 | +60.0 | 0.0 | +60.0 |
| Train | 3B | D | F | 149 | 55/0 | 50 | [53,61] | 35.81 | 48.12 | 60.93 | 57.27 | -18.4 | +22.7 | +4.3 |
|  |  | D | N | 127 | 37/0 | 35 | [35,41] | 28.56 | 37.88 | 41.95 | 38.00 | -15.9 | +8.3 | -7.6 |
|  |  | L | F | 141 | 55/0 | 47 | [51,61] | 32.46 | 45.75 | 55.55 | 55.67 | -1.7 | +13.5 | +11.8 |
|  |  | L | N | 117 | 37/0 | 35 | [35,39] | 27.00 | 36.00 | 39.85 | 37.33 | -9.8 | +8.5 | -1.3 |
|  | 7B | D | F | 64 | 10/0 | 10 | [10,11] | 10.36 | 11.88 | 14.06 | 10.67 | -30.4 | +20.0 | -10.4 |
|  |  | D | N | 65 | 12/0 | 12 | [12,13] | 11.56 | 13.38 | 14.03 | 12.67 | -16.2 | +10.8 | -5.4 |
|  |  | L | F | 72 | 9/0 | 6 | [6,12] | 7.94 | 9.50 | 15.97 | 9.33 | -42.0 | +9.2 | -32.8 |
|  |  | L | N | 69 | 12/0 | 10 | [10,13] | 7.67 | 9.88 | 17.03 | 11.50 | -33.6 | +8.2 | -25.3 |
| Repeat | 3B | D | F | 147 | 54/0 | 50 | [53,60] | 35.27 | 46.25 | 59.86 | 56.50 | -18.3 | +20.2 | +1.9 |
|  |  | D | N | 124 | 36/0 | 33 | [34,42] | 28.42 | 36.50 | 41.81 | 38.00 | -19.2 | +12.7 | -6.5 |
|  |  | L | F | 139 | 56/0 | 49 | [52,61] | 32.18 | 45.75 | 56.33 | 56.50 | -1.0 | +10.3 | +9.3 |
|  |  | L | N | 117 | 37/0 | 35 | [36,40] | 27.33 | 36.12 | 40.00 | 37.83 | -10.4 | +11.9 | +1.5 |
|  | 7B | D | F | 68 | 10/0 | 10 | [10,11] | 10.65 | 12.25 | 15.53 | 10.67 | -39.2 | +18.8 | -20.4 |
|  |  | D | N | 66 | 13/0 | 13 | [13,14] | 11.81 | 13.88 | 14.39 | 13.67 | -11.5 | +18.0 | +6.5 |
|  |  | L | F | 74 | 10/0 | 10 | [10,14] | 8.29 | 11.38 | 16.86 | 11.83 | -40.7 | +4.8 | -35.9 |
|  |  | L | N | 69 | 13/0 | 12 | [12,14] | 7.74 | 10.38 | 16.00 | 13.17 | -19.6 | -2.2 | -21.7 |


## integer-solutions

**All successful integer settings on the receipt in [menu-answers](switches.md#menu-answers).** M lists the sum $s$ assigned to the predicted receipt, out of 384. C lists its count $r$ of sites, out of $K$. Ranges include both endpoints. Both means the amount and literal rows coincide. $M^*$ includes the two suppression settings. Single and Nine denote the two executions. Flags cover a cap or a tie at any step, whether or not the answer is correct. Common counts require the same setting to succeed in both executions. Min and Max allow either grade on flagged calls.

| K | Read | Grade | Total | Successful settings / Single | Successful settings / Nine | Flagged settings / Single | Flagged settings / Nine | Common count / Min | Common count / Obs. | Common count / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | M | Both | 383 | ∅ | ∅ | 378–380 | 382–383 | 0 | 0 | 0 |
| 96 | $M^{*}$ | Both | 385 | ∅ | ∅ | 378–380, 384 | 382–384 | 0 | 0 | 1 |
| 96 | C | Amt. | 95 | 83–95 | 83–95 | 74, 93, 95 | 73, 85, 93 | 10 | 13 | 13 |
| 96 | C | Lit. | 95 | 83–88, 93, 95 | 83–88, 93 | 74, 93, 95 | 73, 85, 93 | 5 | 7 | 7 |
| 384 | M | Both | 383 | 258–383 | 257–383 | 252–254, 256–257 | 252, 254–256 | 126 | 126 | 130 |
| 384 | $M^{*}$ | Both | 385 | 258–384 | 257–384 | 252–254, 256–257 | 252, 254–256 | 127 | 127 | 131 |
| 384 | C | Both | 383 | 371–383 | 371–383 | ∅ | 362 | 13 | 13 | 13 |
