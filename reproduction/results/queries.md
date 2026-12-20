# Visual queries, delimiter queries and prefix sums

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Which queries receive the offsets?](#role-contrast)
- [Freeing every tie and cap.](#role-free)
- [Which gains follow the same pattern?](#role-cells)
- [Which images can the delimiters see?](#visible-weights)
- [Same inputs under different layouts.](#role-drift)
- [When do total successes and recoveries agree?](#same-query)
- [Two ways to compare the same recorded successes.](#prefix-pairs)
- [Retrospective precision check on the paired 18-row photo readings.](#prefix-pair-limits)
- [Same first weighted query, opposite ranking on a gain.](#partial-schedule)

## role-contrast

**Which queries receive the offsets?** The 22-row batch reuses the photo inputs of [photo-match-primary](starts.md#photo-match-primary) and recomputes all grades. M and C count recoveries on the new gains. Net gives their difference in answers or the change in that difference. Divide by 1,088 or 628 requests and multiply by 100 for points. The limits cover all 16 entries in one nominal family.

| Term | Familiar / M | Familiar / C | Familiar / Net | Familiar / Points | Familiar / 95% limits | Single / M | Single / C | Single / Net | Single / Points | Single / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 46 | 106 | -60 | -5.51 | [-8.50,-2.53] | 27 | 71 | -44 | -7.01 | [-10.52,-3.49] |
| V | 80 | 88 | -8 | -0.74 | [-3.43,1.96] | 39 | 53 | -14 | -2.23 | [-5.32,0.86] |
| D | 86 | 70 | 16 | 1.47 | [-1.37,4.31] | 51 | 44 | 7 | 1.11 | [-2.04,4.27] |
| Q | 99 | 58 | 41 | 3.77 | [0.93,6.60] | 58 | 34 | 24 | 3.82 | [0.60,7.04] |
| Q-V | — | — | 49 | 4.50 | [2.31,6.70] | — | — | 38 | 6.05 | [2.61,9.49] |
| D-P | — | — | 76 | 6.99 | [3.88,10.09] | — | — | 51 | 8.12 | [3.66,12.58] |
| Q-D | — | — | 25 | 2.30 | [0.83,3.77] | — | — | 17 | 2.71 | [0.29,5.12] |
| V-P | — | — | 52 | 4.78 | [2.28,7.28] | — | — | 30 | 4.78 | [1.77,7.78] |


## role-free

**Freeing every tie and cap.** Counts after allowing either grade at each flagged call and recomputing gains. For each term the two columns per panel give separate bounds on the first layout and its exchange. Use the full panel sizes to convert signed counts to points.

| Term | Familiar / First | Familiar / Swap | Single / First | Single / Swap |
| --- | ---: | ---: | ---: | ---: |
| Gains | [124,146] | [124,146] | [87,99] | [87,99] |
| P | [-71,-44] | [-71,-44] | [-54,-39] | [-54,-39] |
| V | [-14,-2] | [-14,-2] | [-20,-9] | [-20,-9] |
| D | [11,26] | [11,26] | [2,13] | [2,13] |
| Q | [30,56] | [30,56] | [17,31] | [17,31] |
| Q-V | [39,63] | [39,63] | [28,48] | [28,48] |
| D-P | [58,94] | [58,94] | [43,66] | [43,66] |
| Q-D | [13,37] | [13,37] | [9,25] | [9,25] |
| V-P | [33,66] | [33,66] | [20,45] | [20,45] |


## role-cells

**Which gains follow the same pattern?** Each treatment gives a cell (neither, C alone, M alone or both). On gains where P and Q differ, count the two exact matches of V and D to the endpoints. Rest includes any other pair of cells. Where P and Q agree, the final three counts show a departure by V, D or either. The last count takes their union.

| Panel | Order | Gains | Different P and Q cells / Total | Different P and Q cells / ${V{=}P,D{=}Q}$ | Different P and Q cells / ${V{=}Q,D{=}P}$ | Different P and Q cells / Rest | Same P and Q cell / Total | Same P and Q cell / V | Same P and Q cell / D | Same P and Q cell / Either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | First | 131 | 91 | 25 | 4 | 62 | 40 | 1 | 2 | 3 |
| Familiar | Swap | 131 | 91 | 25 | 4 | 62 | 40 | 1 | 2 | 3 |
| Single | First | 88 | 61 | 18 | 1 | 42 | 27 | 1 | 2 | 3 |
| Single | Swap | 88 | 61 | 18 | 1 | 42 | 27 | 1 | 2 | 3 |


## visible-weights

**Which images can the delimiters see?** Pairs list the left and right images in display order. Pick is the predicted image. Early gives the sum of visual multipliers at each of the first closer and second opener, where only the left image is visible. Last gives both sums at the last closer. On applies the factors shown (P and D at delimiters). Off uses unit factors (V and Q at delimiters). All four masks agree from the question through decoding. These are coefficients before multiplying by exponentiated logits.

| Pick | Arm | Sites | Factors if on | Early sum / Off | Early sum / On | Last sums / Off | Last sums / On | Question / Sums |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Left | B | (144,144) | (1,1) | 144 | 144 | (144,144) | (144,144) | (144,144) |
| Left | M | (144,144) | (7/4,1/4) | 144 | 252 | (144,144) | (252,36) | (252,36) |
| Left | C | (252,36) | (4/7,4) | 252 | 144 | (252,36) | (144,144) | (144,144) |
| Left | O | (252,36) | (1,1) | 252 | 252 | (252,36) | (252,36) | (252,36) |
| Right | B | (144,144) | (1,1) | 144 | 144 | (144,144) | (144,144) | (144,144) |
| Right | M | (144,144) | (1/4,7/4) | 144 | 36 | (144,144) | (36,252) | (36,252) |
| Right | C | (36,252) | (4,4/7) | 36 | 144 | (36,252) | (144,144) | (144,144) |
| Right | O | (36,252) | (1,1) | 36 | 36 | (36,252) | (36,252) | (36,252) |


## role-drift

**Same inputs under different layouts.** Compare the first 22-row layout to the exchange on all 22 rows (Swap) or to the paired photo comparison on 14 shared rows (Earlier). Count readings with changed first-logit digest, first gap, sequence of active gaps, first-step tie, any-step tie, token sequence, length, cap, answer or grade. Track gains from the first layout to Swap or from Earlier to the first, holding preview choices fixed.

| Panel | Other | Total | Entries that differ / Logits | Entries that differ / Gap | Entries that differ / All | Entries that differ / First | Entries that differ / Tie | Entries that differ / IDs | Entries that differ / Len | Entries that differ / Cap | Entries that differ / Text | Entries that differ / Grade | Gains / Kept | Gains / Lost | Gains / New |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Swap | 23936 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 131 | 0 | 0 |
| Familiar | Earlier | 15232 | 4592 | 1977 | 3418 | 60 | 69 | 27 | 12 | 0 | 27 | 23 | 131 | 0 | 0 |
| Single | Swap | 13816 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 88 | 0 | 0 |
| Single | Earlier | 8792 | 2128 | 1009 | 1650 | 25 | 25 | 16 | 6 | 0 | 16 | 12 | 87 | 0 | 1 |


## same-query

**When do total successes and recoveries agree?** Retrospective check on the 22-row comparison. Signed M minus C counts on all requests split into gains and all others. Each bracket frees any tied or capped grades as in [role-free](queries.md#role-free). The two layouts give identical entries. The columns add at the observed counts. Their separate extrema need not add.

| Term | Familiar / All | Familiar / All | Familiar / Gains | Familiar / Gains | Familiar / Other | Familiar / Other | Single / All | Single / All | Single / Gains | Single / Gains | Single / Other | Single / Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | -28 | [-50,-9] | -60 | [-71,-44] | 32 | [11,46] | -20 | [-36,-2] | -44 | [-54,-39] | 24 | [12,41] |
| V | 71 | [56,89] | -8 | [-14,-2] | 79 | [62,98] | 29 | [18,47] | -14 | [-20,-9] | 43 | [34,60] |
| D | 109 | [89,128] | 16 | [11,26] | 93 | [69,112] | 64 | [51,76] | 7 | [2,13] | 57 | [45,68] |
| Q | 211 | [193,228] | 41 | [30,56] | 170 | [148,189] | 110 | [101,119] | 24 | [17,31] | 86 | [78,95] |
| Q-V | 140 | [104,172] | 49 | [39,63] | 91 | [57,120] | 81 | [54,101] | 38 | [28,48] | 43 | [20,58] |
| D-P | 137 | [98,178] | 76 | [58,94] | 61 | [26,98] | 84 | [53,112] | 51 | [43,66] | 33 | [6,55] |
| Q-D | 102 | [65,139] | 25 | [13,37] | 77 | [45,112] | 46 | [25,68] | 17 | [9,25] | 29 | [15,46] |
| V-P | 99 | [65,139] | 52 | [33,66] | 47 | [19,84] | 49 | [20,83] | 30 | [20,45] | 19 | [-6,48] |


## prefix-pairs

**Two ways to compare the same recorded successes.** Within each row the two masks are $X$ then $Y$. A two-letter column gives M minus C on gains, with the first letter selecting the mask for M and the second for C. F and R give direct changes from C alone to M alone and the reverse. The first block of four columns compares $XX$ with $YY$ and the second compares $XY$ with $YX$. $a_M$ measures the change in M from $X$ to $Y$, $a_C$ the change in C from $Y$ to $X$. Both pairings have the same movement $\Omega$ and grouped lower bound $L_2$. Photo and receipt entries count requests. Page entries give points over the full panel, A for ANLS and E for exact grading. The paired 7B photo runs use 18 or 22 rows and the designated grade. Old photos and test receipts use the separate runs in the earlier start comparison. Overlapping rows do not supply independent repetitions.

| Panel | XY | Gain | a<sub>M</sub> | a<sub>C</sub> | Same mask / XX | Same mask / YY | Same mask / F | Same mask / R | Matched sums / XY | Matched sums / YX | Matched sums / F | Matched sums / R | Either / L<sub>2</sub> | Either / Ω |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar 18 | PQ | 131 | 51 | 48 | -59 | 40 | 22 | 1 | -11 | -8 | 0 | 0 | 84 | 92 |
| Single 18 | PQ | 87 | 31 | 37 | -45 | 23 | 16 | 0 | -8 | -14 | 0 | 1 | 54 | 61 |
| Familiar 22 | PQ | 131 | 53 | 48 | -60 | 41 | 23 | 1 | -12 | -7 | 0 | 0 | 83 | 91 |
| Single 22 | PQ | 88 | 31 | 37 | -44 | 24 | 16 | 0 | -7 | -13 | 0 | 1 | 54 | 61 |
| Familiar 22 | VD | 131 | 6 | 18 | -8 | 16 | 4 | 1 | 10 | -2 | 0 | 1 | 37 | 44 |
| Single 22 | VD | 88 | 12 | 9 | -14 | 7 | 3 | 0 | -5 | -2 | 1 | 1 | 31 | 36 |
| Old photos 3B | PQ | 259 | 57 | 47 | -28 | 76 | 18 | 1 | 19 | 29 | 0 | 0 | 96 | 103 |
| Old photos 7B | PQ | 134 | 55 | 52 | -62 | 45 | 24 | 1 | -10 | -7 | 0 | 0 | 82 | 90 |
| Receipts 3B | PQ | 102 | 3 | 18 | -24 | -3 | 2 | 0 | -6 | -21 | 0 | 1 | 23 | 28 |
| Receipts 7B | PQ | 47 | 4 | 8 | -13 | -1 | 2 | 0 | -5 | -9 | 0 | 0 | 17 | 24 |
| Pages 7B A | PQ | 18.22 | -0.47 | 0.67 | -12.98 | -12.78 | 0.06 | 0.01 | -12.32 | -13.45 | 0.14 | 0.01 | 4.23 | 4.49 |
| Pages Smol A | PQ | 19.33 | -0.86 | 1.76 | -12.41 | -11.51 | 0.03 | 0.09 | -10.65 | -13.27 | 0.00 | 0.91 | 5.06 | 5.35 |
| Pages 7B E | PQ | 21.02 | -0.26 | 0.49 | -16.50 | -16.28 | 0.00 | 0.24 | -16.02 | -16.77 | 0.00 | 0.00 | 3.96 | 4.19 |
| Pages Smol E | PQ | 0.74 | 0.00 | 0.00 | -0.69 | -0.69 | 0.00 | 0.00 | -0.69 | -0.69 | 0.00 | 0.00 | 0.00 | 0.00 |


## prefix-pair-limits

**Retrospective precision check on the paired 18-row photo readings.** The first two rows compare balanced to skewed nominal prefix totals separately for M and C on gains. Next come M minus C on gains with the same skewed or balanced totals, followed by the change between these two contrasts. The last two rows compare M and C over all requests. The Flags columns allow either grade at each tie or cap. The last two columns per panel give estimates and nominal simultaneous 95% limits in points, dividing by all 1,088 or 628 requests and multiplying by 100.

| Comparison | Familiar / Count | Familiar / Flags | Familiar / Points | Familiar / 95% limits | Single / Count | Single / Flags | Single / Points | Single / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M, Q minus P | +51 | [41,68] | 4.69 | [2.48,6.89] | +31 | [27,37] | 4.94 | [2.48,7.40] |
| C, P minus Q | +48 | [37,55] | 4.41 | [2.31,6.51] | +37 | [30,46] | 5.89 | [2.78,9.01] |
| 7:1, gains | -11 | [-28,2] | -1.01 | [-3.76,1.73] | -8 | [-16,-2] | -1.27 | [-4.00,1.46] |
| 1:1, gains | -8 | [-13,3] | -0.74 | [-2.96,1.49] | -14 | [-21,-8] | -2.23 | [-4.84,0.38] |
| $a_M-a_C$, gains | +3 | [-10,26] | 0.28 | [-2.01,2.56] | -6 | [-17,6] | -0.96 | [-3.83,1.92] |
| 7:1, all | +117 | [89,132] | 10.75 | [5.41,16.10] | +67 | [57,87] | 10.67 | [4.62,16.71] |
| 1:1, all | +68 | [50,81] | 6.25 | [2.26,10.24] | +23 | [9,30] | 3.66 | [-1.21,8.53] |


## partial-schedule

**Same first weighted query, opposite ranking on a gain.** P margins $F-\theta(s)$ at 288 sites. Pass gives B,M,C,O for either variant. A zero fails. Q always gives $0101$.

| ρ | All partial rows / M | All partial rows / C | Keep first row / M | Keep first row / C | Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% | -0.1240 | +0.0944 | -0.1240 | +0.0944 | 0011 |
| 2% | -0.0427 | +0.0240 | -0.0509 | +0.0266 | 0011 |
| 3% | -0.0010 | -0.0103 | -0.0134 | -0.0064 | 0001 |
| 4% | +0.0415 | -0.0441 | +0.0249 | -0.0389 | 0101 |
