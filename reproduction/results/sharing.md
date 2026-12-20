# Sharing a page prediction between questions

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Choosing a page on the original displays.](#borrow-levels)
- [Comparison with a uniformly chosen page.](#borrow-uniform)
- [Comparison with an external prompt.](#borrow-outside)
- [Sharing one preview on three pages.](#borrow-share)
- [Where to spend the budget on three pages.](#borrow-spend)
- [Changing partners on 952 constructed inputs.](#pair-levels)
- [Changing the supplier.](#pair-donor)
- [Aligned and Mixed minus each alternative.](#pair-controls)
- [What the second question borrows.](#hybrid-levels)
- [Sensitivity to pairing.](#hybrid-tests)

## borrow-levels

**Choosing a page on the original displays.** ANLS points on 813 two-page and 334 three-page inputs. Sites gives the chosen page's share of 384 sites. S denotes SmolVLM2. External averages one uniform draw from 32 prompts. Omit overlap uses 31. Share includes the supplier's own answer, whereas Borrow always uses another question.

| Pages | Reader | Sites | Own a | Borrow b | Uniform u | External e | Omit overlap | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3B | 336 | 70.57 | 68.09 | 51.85 | 51.16 | 51.13 | 68.36 |
| 2 | 3B | 384 | 73.22 | 69.86 | 49.79 | 48.62 | 48.54 | 70.43 |
| 2 | 7B | 336 | 75.27 | 73.43 | 55.68 | 54.86 | 54.80 | 73.63 |
| 2 | 7B | 384 | 77.44 | 74.32 | 53.04 | 52.04 | 51.98 | 74.78 |
| 2 | S | 336 | 45.03 | 43.66 | 32.74 | 31.51 | 31.44 | 43.81 |
| 2 | S | 384 | 45.38 | 43.63 | 31.92 | 30.92 | 30.86 | 43.94 |
| 3 | 3B | 336 | 67.31 | 64.54 | 41.74 | 40.80 | 40.58 | 65.05 |
| 3 | 3B | 384 | 71.13 | 65.90 | 41.73 | 41.64 | 41.42 | 67.41 |
| 3 | 7B | 336 | 71.10 | 68.22 | 47.31 | 47.03 | 46.76 | 68.58 |
| 3 | 7B | 384 | 75.04 | 70.84 | 44.83 | 44.69 | 44.44 | 71.60 |
| 3 | S | 336 | 42.92 | 40.73 | 27.20 | 27.57 | 27.43 | 41.24 |
| 3 | S | 384 | 44.31 | 41.77 | 27.10 | 26.73 | 26.61 | 42.40 |


## borrow-uniform

**Comparison with a uniformly chosen page.** Differences in ANLS points. A positive first column of differences and a positive last column imply that borrowing retains more than half the gain. Limits are simultaneous over 48 contrasts in each page count, including those in [borrow-outside](sharing.md#borrow-outside).

| Pages | Reader | Sites | a-u | b-u | a-b | (b-u)-(a-b) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3B | 336 | 18.73 [14.52,22.93] | 16.24 [12.13,20.36] | 2.48 [-0.31,5.27] | 13.76 [8.13,19.39] |
| 2 | 3B | 384 | 23.43 [19.18,27.68] | 20.07 [15.46,24.68] | 3.36 [0.71,6.01] | 16.71 [10.50,22.91] |
| 2 | 7B | 336 | 19.59 [15.70,23.48] | 17.75 [13.85,21.66] | 1.84 [-0.74,4.42] | 15.91 [10.56,21.27] |
| 2 | 7B | 384 | 24.40 [19.95,28.84] | 21.28 [16.52,26.03] | 3.12 [0.77,5.47] | 18.16 [12.12,24.19] |
| 2 | S | 336 | 12.29 [8.97,15.60] | 10.92 [7.77,14.07] | 1.37 [-0.84,3.57] | 9.56 [5.25,13.86] |
| 2 | S | 384 | 13.46 [10.01,16.90] | 11.70 [8.31,15.10] | 1.75 [-0.29,3.79] | 9.95 [5.54,14.37] |
| 3 | 3B | 336 | 25.57 [18.61,32.52] | 22.80 [15.86,29.74] | 2.77 [-2.79,8.32] | 20.04 [9.57,30.50] |
| 3 | 3B | 384 | 29.40 [22.94,35.87] | 24.18 [16.53,31.83] | 5.23 [0.39,10.06] | 18.95 [7.91,30.00] |
| 3 | 7B | 336 | 23.79 [16.29,31.30] | 20.90 [14.45,27.36] | 2.89 [-2.25,8.03] | 18.02 [9.08,26.95] |
| 3 | 7B | 384 | 30.21 [22.56,37.87] | 26.01 [18.32,33.70] | 4.20 [-0.78,9.19] | 21.81 [11.35,32.27] |
| 3 | S | 336 | 15.71 [9.44,21.98] | 13.53 [7.33,19.73] | 2.18 [-2.81,7.18] | 11.35 [1.99,20.70] |
| 3 | S | 384 | 17.21 [11.05,23.36] | 14.67 [8.46,20.87] | 2.54 [-2.12,7.20] | 12.13 [3.04,21.22] |


## borrow-outside

**Comparison with an external prompt.** The same 48-contrast families as in [borrow-uniform](sharing.md#borrow-uniform) apply. The third difference compares External to Uniform. A gain over External can reflect subject matter or wording as well as the structure of the display.

| Pages | Reader | Sites | a-e | b-e | e-u | (b-e)-(a-b) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3B | 336 | 19.41 [14.50,24.32] | 16.93 [12.05,21.81] | -0.68 [-2.83,1.46] | 14.45 [8.19,20.70] |
| 2 | 3B | 384 | 24.60 [19.39,29.81] | 21.24 [15.70,26.78] | -1.17 [-3.73,1.39] | 17.88 [10.93,24.82] |
| 2 | 7B | 336 | 20.41 [15.68,25.15] | 18.57 [13.80,23.35] | -0.82 [-3.17,1.52] | 16.74 [10.70,22.78] |
| 2 | 7B | 384 | 25.40 [19.98,30.81] | 22.28 [16.63,27.93] | -1.00 [-3.80,1.79] | 19.16 [12.41,25.91] |
| 2 | S | 336 | 13.52 [9.54,17.50] | 12.16 [8.46,15.85] | -1.24 [-2.86,0.39] | 10.79 [6.20,15.39] |
| 2 | S | 384 | 14.46 [10.41,18.52] | 12.71 [8.80,16.63] | -1.01 [-2.70,0.69] | 10.96 [6.21,15.71] |
| 3 | 3B | 336 | 26.51 [18.62,34.40] | 23.74 [15.71,31.78] | -0.94 [-4.65,2.77] | 20.98 [9.64,32.32] |
| 3 | 3B | 384 | 29.49 [21.96,37.02] | 24.26 [15.59,32.93] | -0.08 [-4.10,3.94] | 19.04 [7.19,30.88] |
| 3 | 7B | 336 | 24.07 [16.16,31.99] | 21.19 [14.10,28.28] | -0.28 [-3.54,2.97] | 18.30 [8.78,27.82] |
| 3 | 7B | 384 | 30.35 [22.21,38.49] | 26.15 [17.77,34.53] | -0.14 [-4.53,4.26] | 21.95 [10.81,33.08] |
| 3 | S | 336 | 15.34 [9.07,21.62] | 13.16 [6.85,19.48] | 0.37 [-2.28,3.01] | 10.98 [1.48,20.48] |
| 3 | S | 384 | 17.58 [11.25,23.91] | 15.04 [8.56,21.52] | -0.37 [-3.15,2.40] | 12.50 [3.16,21.85] |


## borrow-share

**Sharing one preview on three pages.** Share minus each rule in ANLS points over 334 inputs. Limits cover all 42 contrasts.

| Reader | Sites | Spread | Fixed list | Assigned list | Fresh long |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3B | 336 | 13.30 [6.06,20.53] | 7.70 [0.27,15.13] | -0.37 [-7.89,7.16] | -2.25 [-5.87,1.36] |
| 3B | 384 | 15.65 [7.74,23.57] | 10.05 [1.96,18.15] | 1.99 [-6.12,10.09] | -3.72 [-6.93,-0.51] |
| 7B | 336 | 6.79 [-1.44,15.01] | 2.11 [-5.30,9.53] | -5.38 [-12.12,1.36] | -2.53 [-6.25,1.20] |
| 7B | 384 | 9.81 [0.62,19.00] | 5.14 [-3.40,13.67] | -2.36 [-10.11,5.40] | -3.44 [-7.11,0.23] |
| S | 336 | 8.54 [0.87,16.20] | 4.56 [-2.84,11.96] | -1.80 [-9.13,5.53] | -1.68 [-5.09,1.74] |
| S | 384 | 9.69 [1.51,17.88] | 5.72 [-2.24,13.68] | -0.64 [-8.53,7.25] | -1.91 [-5.08,1.26] |


## borrow-spend

**Where to spend the budget on three pages.** Share minus each rule in ANLS points on 334 inputs. The same family of 42 contrasts applies.

| Reader | Sites | Widen one | Widen two | All 768 |
| --- | ---: | ---: | ---: | ---: |
| 3B | 336 | 14.03 [6.91,21.15] | 14.44 [7.28,21.61] | -0.69 [-7.93,6.55] |
| 3B | 384 | 16.38 [8.55,24.21] | 16.80 [8.98,24.61] | 1.66 [-6.24,9.57] |
| 7B | 336 | 7.81 [-0.03,15.65] | 7.40 [-0.96,15.76] | -4.48 [-11.95,2.99] |
| 7B | 384 | 10.83 [2.06,19.61] | 10.42 [1.04,19.80] | -1.46 [-9.82,6.90] |
| S | 336 | 12.77 [5.57,19.96] | 11.33 [3.96,18.69] | 2.92 [-3.93,9.76] |
| S | 384 | 13.92 [6.31,21.53] | 12.49 [4.64,20.33] | 4.08 [-3.03,11.18] |


## pair-levels

**Changing partners on 952 constructed inputs.** ANLS by supplier and by pairing. Each of the final five rules spends 1,152 sites per pair. Limits on the differences cover 60 contrasts across 119 resampling units.

| Reader | Sites | Own | Same | Cross | Uniform | Aligned | Mixed | Short | Balanced | Widen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | 336 | 78.30 | 77.58 | 27.52 | 52.11 | 77.94 | 52.91 | 76.43 | 76.25 | 72.54 |
| 3B | 384 | 79.37 | 78.45 | 13.31 | 45.67 | 78.91 | 46.34 | 77.04 | 76.25 | 72.54 |
| 7B | 336 | 78.83 | 78.60 | 32.11 | 55.13 | 78.72 | 55.47 | 76.37 | 78.81 | 75.86 |
| 7B | 384 | 81.52 | 80.58 | 12.60 | 46.46 | 81.05 | 47.06 | 78.96 | 78.81 | 75.86 |
| S | 336 | 50.54 | 50.72 | 13.49 | 32.10 | 50.63 | 32.01 | 48.73 | 46.31 | 44.54 |
| S | 384 | 53.52 | 53.25 | 9.62 | 31.36 | 53.38 | 31.57 | 51.69 | 46.31 | 44.54 |


## pair-donor

**Changing the supplier.** Relative to a uniform page choice and comparing Aligned with Mixed. ANLS points and simultaneous limits for the same 952 inputs as the preceding panel.

| Reader | Sites | Own - Uniform | Same - Uniform | Cross - Uniform | Aligned - Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3B | 336 | 26.19 [22.76,29.62] | 25.47 [21.88,29.06] | -24.59 [-28.38,-20.80] | 25.03 [21.46,28.60] |
| 3B | 384 | 33.70 [30.07,37.32] | 32.78 [28.84,36.72] | -32.36 [-36.36,-28.37] | 32.57 [28.68,36.46] |
| 7B | 336 | 23.71 [20.11,27.30] | 23.47 [19.77,27.18] | -23.02 [-26.66,-19.38] | 23.24 [19.74,26.75] |
| 7B | 384 | 35.07 [31.34,38.79] | 34.13 [30.06,38.20] | -33.86 [-37.95,-29.77] | 33.99 [30.02,37.97] |
| S | 336 | 18.44 [15.20,21.67] | 18.62 [15.11,22.14] | -18.61 [-21.65,-15.58] | 18.62 [15.49,21.75] |
| S | 384 | 22.16 [19.02,25.30] | 21.89 [18.43,25.35] | -21.74 [-24.86,-18.61] | 21.81 [18.62,25.01] |


## pair-controls

**Aligned and Mixed minus each alternative.** Reversals appear once per setting (S, B, W in column order). None meets the joint criterion against Short or the best alternative.

| Rule | Reader | Sites | vs. Short | vs. Balanced | vs. Widen | Reversal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 3B | 336 | 1.50 [-1.70,4.71] | 1.68 [-2.13,5.50] | 5.40 [1.37,9.43] | W |
| Aligned | 3B | 384 | 1.87 [-1.61,5.35] | 2.66 [-2.08,7.39] | 6.37 [1.95,10.80] | W |
| Aligned | 7B | 336 | 2.35 [-1.08,5.78] | -0.09 [-3.42,3.24] | 2.86 [-0.60,6.32] | None |
| Aligned | 7B | 384 | 2.09 [-1.60,5.79] | 2.25 [-2.31,6.81] | 5.19 [1.14,9.24] | W |
| Aligned | S | 336 | 1.90 [-0.89,4.70] | 4.33 [0.34,8.32] | 6.09 [2.66,9.53] | B, W |
| Aligned | S | 384 | 1.69 [-1.15,4.53] | 7.08 [2.58,11.57] | 8.84 [5.15,12.53] | B, W |
| Mixed | 3B | 336 | -23.53 [-27.65,-19.40] | -23.35 [-27.35,-19.34] | -19.63 [-23.69,-15.57] |  |
| Mixed | 3B | 384 | -30.70 [-35.24,-26.17] | -29.91 [-34.71,-25.12] | -26.20 [-30.55,-21.85] |  |
| Mixed | 7B | 336 | -20.89 [-25.18,-16.60] | -23.33 [-27.25,-19.42] | -20.39 [-24.18,-16.60] |  |
| Mixed | 7B | 384 | -31.90 [-36.53,-27.27] | -31.75 [-36.38,-27.11] | -28.80 [-32.85,-24.75] |  |
| Mixed | S | 336 | -16.71 [-20.15,-13.28] | -14.29 [-18.25,-10.34] | -12.53 [-15.74,-9.32] |  |
| Mixed | S | 384 | -20.12 [-23.71,-16.54] | -14.74 [-18.88,-10.59] | -12.97 [-16.30,-9.64] |  |


## hybrid-levels

**What the second question borrows.** Mean source-reference ANLS in points across both questions. Gap subtracts Mixed from Aligned before rounding. Own uses each question's own prediction on both axes.

| Size | Borrow | Aligned | Mixed | Gap |
| --- | ---: | ---: | ---: | ---: |
| 3B | Own | 77.90 | 77.90 | 0.00 |
| 3B | Sites | 76.07 | 54.35 | 21.72 |
| 3B | Weights | 76.83 | 65.54 | 11.28 |
| 3B | Both | 77.60 | 52.69 | 24.91 |
| 7B | Own | 78.78 | 78.78 | 0.00 |
| 7B | Sites | 77.34 | 55.82 | 21.52 |
| 7B | Weights | 78.17 | 70.22 | 7.96 |
| 7B | Both | 78.66 | 55.43 | 23.23 |


## hybrid-tests

**Sensitivity to pairing.** Difference subtracts the Weights gap from the Sites gap. Excess subtracts the best gap with fixed sites from the Both gap. The last column gives separate extrema under changes to flagged grades.

| Size | Gap | 95% limits | Free grades |
| --- | ---: | ---: | ---: |
| 3B | Sites | [18.34,25.10] | [17.50,23.25] |
| 3B | Weights | [8.55,14.01] | [7.79,12.99] |
| 3B | Difference | [7.55,13.32] | [6.50,13.46] |
| 3B | Both | [21.56,28.25] | [20.62,26.32] |
| 3B | Excess | [1.76,8.02] | [-7.46,7.04] |
| 7B | Sites | [17.98,25.07] | [16.85,23.37] |
| 7B | Weights | [5.83,10.08] | [4.88,9.77] |
| 7B | Difference | [10.32,16.81] | [9.24,16.33] |
| 7B | Both | [19.91,26.55] | [19.01,24.66] |
| 7B | Excess | [4.22,11.06] | [-4.58,9.63] |
