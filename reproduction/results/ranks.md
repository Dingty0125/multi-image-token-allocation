# Ranking and gain membership

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [When is the sign of nE forced?](#forced)
- [Question-dependent ranking on both receipts (RR).](#rr-counts)
- [Which requests are still gains?](#rr-link)
- [Signed contribution per request by width.](#rr-level)
- [Changes between widths under each ranking and in paired comparisons.](#rr-change)
- [Allowing all tied or capped answers to change grade.](#rr-free)
- [Pooled bounds on nS in signed units.](#limits-pool)
- [Group bounds on nS.](#limits-pair)

## forced

**When is the sign of $nE$ forced?** We count gains $g_i$, signed sums $D_i$ and common gains $k$. Net is $nS+nE$ for $n=1{,}488$. Bound is the signed amount of $nE$ required by the pooled histograms. Free allows arbitrary flagged grades. Zero means neither direction is required. D and L grade amounts and strings. F and N use fixed and native totals.

| Size | Gr. | Lists | Path | g<sub>0</sub> | D<sub>0</sub> | g<sub>1</sub> | D<sub>1</sub> | k | nS | nE | Net | Bound | Flags | Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | SS | F | 489 | -311 | 382 | +134 | 152 | +177 | +268 | +445 | 0 | 782 | 0 |
| 3B | D | SS | N | 442 | -237 | 382 | +134 | 135 | +145 | +226 | +371 | 0 | 698 | 0 |
| 3B | D | GG | F | 292 | -136 | 632 | -150 | 131 | +77 | -91 | -14 | 0 | 843 | 0 |
| 3B | D | GG | N | 275 | -100 | 632 | -150 | 116 | +62 | -112 | -50 | 0 | 859 | 0 |
| 3B | D | RR | F | 98 | -80 | 776 | -370 | 37 | +34 | -324 | -290 | -272 | 1154 | -12 |
| 3B | D | RR | N | 90 | -58 | 776 | -370 | 34 | +24 | -336 | -312 | -280 | 1265 | -12 |
| 7B | D | SS | F | 461 | -316 | 181 | -13 | 67 | +45 | +258 | +303 | +135 | 1085 | 0 |
| 7B | D | SS | N | 514 | -350 | 181 | -13 | 66 | +49 | +288 | +337 | +169 | 1082 | 0 |
| 7B | D | GG | F | 351 | -211 | 471 | -116 | 99 | +78 | +17 | +95 | 0 | 1244 | 0 |
| 7B | D | GG | N | 326 | -182 | 471 | -116 | 79 | +60 | +6 | +66 | 0 | 1231 | 0 |
| 7B | D | RR | F | 231 | -156 | 664 | -290 | 56 | +44 | -178 | -134 | -59 | 1174 | 0 |
| 7B | D | RR | N | 215 | -128 | 664 | -290 | 55 | +39 | -201 | -162 | -75 | 1135 | 0 |
| 3B | L | SS | F | 462 | -271 | 365 | +140 | 147 | +164 | +247 | +411 | 0 | 782 | 0 |
| 3B | L | SS | N | 421 | -228 | 365 | +140 | 127 | +138 | +230 | +368 | 0 | 698 | 0 |
| 3B | L | GG | F | 261 | -106 | 608 | -105 | 117 | +68 | -67 | +1 | 0 | 843 | 0 |
| 3B | L | GG | N | 261 | -86 | 608 | -105 | 112 | +59 | -78 | -19 | 0 | 859 | 0 |
| 3B | L | RR | F | 88 | -68 | 745 | -370 | 31 | +26 | -328 | -302 | -282 | 1154 | -24 |
| 3B | L | RR | N | 83 | -56 | 745 | -370 | 29 | +23 | -337 | -314 | -287 | 1265 | -20 |
| 7B | L | SS | F | 425 | -236 | 186 | -16 | 77 | +51 | +169 | +220 | +50 | 1085 | 0 |
| 7B | L | SS | N | 434 | -220 | 186 | -16 | 68 | +46 | +158 | +204 | +34 | 1082 | 0 |
| 7B | L | GG | F | 252 | -134 | 364 | -81 | 63 | +37 | +16 | +53 | 0 | 1244 | 0 |
| 7B | L | GG | N | 176 | -82 | 364 | -81 | 43 | +19 | -18 | +1 | 0 | 1231 | 0 |
| 7B | L | RR | F | 124 | -65 | 487 | -196 | 41 | +26 | -157 | -131 | -72 | 1174 | 0 |
| 7B | L | RR | N | 99 | -39 | 487 | -196 | 33 | +16 | -173 | -157 | -97 | 1135 | 0 |


## rr-counts

**Question-dependent ranking on both receipts (RR).** Each row grades 1,488 requests. D and L denote parsed amounts and literal matches. F1 and N1 use 96 retained sites with fixed and native totals. The endpoint 4 uses 384 sites in both schedules. After the four success totals we give the gains and their partition. $D$ is M only minus C only on gains. $R$ divides $D$ by the gain count, in points. Flags count tied or capped generations across all four arms.

| Size | Gr. | K | B | M | C | O | Gains | None | C only | M only | Both | D | R | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | F1 | 26 | 26 | 113 | 117 | 98 | 15 | 81 | 1 | 1 | -80 | -81.63 | 910 |
| 3B | D | N1 | 21 | 27 | 87 | 105 | 90 | 26 | 59 | 1 | 4 | -58 | -64.44 | 1021 |
| 3B | D | 4 | 489 | 730 | 1043 | 1212 | 776 | 103 | 419 | 49 | 205 | -370 | -47.68 | 244 |
| 7B | D | F1 | 93 | 117 | 275 | 312 | 231 | 40 | 159 | 3 | 29 | -156 | -67.53 | 664 |
| 7B | D | N1 | 83 | 102 | 228 | 286 | 215 | 57 | 133 | 5 | 20 | -128 | -59.53 | 625 |
| 7B | D | 4 | 540 | 665 | 910 | 1167 | 664 | 166 | 360 | 70 | 68 | -290 | -43.67 | 510 |
| 3B | L | F1 | 19 | 21 | 93 | 102 | 88 | 18 | 69 | 1 | 0 | -68 | -77.27 | 910 |
| 3B | L | N1 | 13 | 19 | 76 | 93 | 83 | 23 | 56 | 0 | 4 | -56 | -67.47 | 1021 |
| 3B | L | 4 | 423 | 662 | 957 | 1115 | 745 | 102 | 413 | 43 | 187 | -370 | -49.66 | 244 |
| 7B | L | F1 | 26 | 38 | 103 | 143 | 124 | 43 | 69 | 4 | 8 | -65 | -52.42 | 664 |
| 7B | L | N1 | 22 | 33 | 70 | 112 | 99 | 49 | 42 | 3 | 5 | -39 | -39.39 | 625 |
| 7B | L | 4 | 281 | 354 | 540 | 725 | 487 | 163 | 242 | 46 | 36 | -196 | -40.25 | 510 |


## rr-link

**Which requests are still gains?** Both counts gains at both widths under RR. Fwd. and Rev. count direct switches from C alone to M alone and the reverse. The signed change (Net) sums the common and membership contributions. For each comparison, Four counts gains at both widths under both rankings. In and Rest split the difference of the two net changes between these requests and their complement. All changes use signed units. F and N use fixed and native totals.

| Setting / Size | Setting / Gr. | Setting / Path | RR at both widths / Both | RR at both widths / Fwd. | RR at both widths / Rev. | RR at both widths / nS | RR at both widths / nE | RR at both widths / Net | RR-SS / Four | RR-SS / In | RR-SS / Rest | RR-GG / Four | RR-GG / In | RR-GG / Rest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | F | 37 | 7 | 0 | +34 | -324 | -290 | 3 | -2 | -733 | 9 | +3 | -279 |
| 3B | D | N | 34 | 4 | 0 | +24 | -336 | -312 | 3 | -1 | -682 | 9 | -1 | -261 |
| 7B | D | F | 56 | 14 | 0 | +44 | -178 | -134 | 6 | +8 | -445 | 14 | -4 | -225 |
| 7B | D | N | 55 | 11 | 0 | +39 | -201 | -162 | 3 | +5 | -504 | 13 | -6 | -222 |
| 3B | L | F | 31 | 3 | 0 | +26 | -328 | -302 | 2 | -2 | -711 | 4 | 0 | -303 |
| 3B | L | N | 29 | 5 | 0 | +23 | -337 | -314 | 2 | -1 | -681 | 7 | -1 | -294 |
| 7B | L | F | 41 | 6 | 0 | +26 | -157 | -131 | 7 | -3 | -348 | 8 | +2 | -186 |
| 7B | L | N | 33 | 3 | 0 | +16 | -173 | -157 | 9 | -4 | -357 | 5 | -2 | -156 |


## rr-level

**Signed contribution per request by width.** We give $H$ under RR and its differences from SS and GG in points for the same requests. Intervals are nominal simultaneous 95% limits jointly with [rr-change](ranks.md#rr-change), separately for each grade. All three rankings use the same predicted image for M, C and O.

| Size | Gr. | Rule | F1 | N1 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3B | D | RR | -5.38 [-8.33,-2.42] | -3.90 [-6.40,-1.39] | -24.87 [-31.05,-18.68] |
| 3B | D | RR-SS | 15.52 [8.94,22.11] | 12.03 [6.31,17.75] | -33.87 [-40.69,-27.05] |
| 3B | D | RR-GG | 3.76 [-1.61,9.14] | 2.82 [-2.03,7.68] | -14.78 [-22.75,-6.82] |
| 7B | D | RR | -10.48 [-14.66,-6.31] | -8.60 [-12.34,-4.86] | -19.49 [-25.40,-13.58] |
| 7B | D | RR-SS | 10.75 [3.75,17.75] | 14.92 [7.87,21.96] | -18.62 [-24.66,-12.57] |
| 7B | D | RR-GG | 3.70 [-2.15,9.54] | 3.63 [-1.92,9.18] | -11.69 [-18.38,-5.01] |
| 3B | L | RR | -4.57 [-7.35,-1.79] | -3.76 [-6.18,-1.35] | -24.87 [-31.21,-18.53] |
| 3B | L | RR-SS | 13.64 [7.28,20.01] | 11.56 [5.85,17.26] | -34.27 [-41.56,-26.99] |
| 3B | L | RR-GG | 2.55 [-2.61,7.72] | 2.02 [-2.42,6.45] | -17.81 [-25.85,-9.77] |
| 7B | L | RR | -4.37 [-6.85,-1.88] | -2.62 [-4.46,-0.78] | -13.17 [-17.55,-8.79] |
| 7B | L | RR-SS | 11.49 [6.05,16.93] | 12.16 [7.01,17.32] | -12.10 [-16.38,-7.81] |
| 7B | L | RR-GG | 4.64 [0.14,9.14] | 2.89 [-0.75,6.53] | -7.73 [-12.54,-2.91] |


## rr-change

**Changes between widths under each ranking and in paired comparisons.** Same uses contributions from requests gained at both widths. In/out uses the rest. For a difference of rules we calculate both terms within each rule before subtraction. The full denominator is 1,488 throughout. All estimates and limits are in points. F and N use fixed and native totals. D and L grade parsed amounts and literal matches.

| Size | Gr. | Rule | Path | Δ H | Same | In/out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | RR | F | -19.49 [-26.90,-12.08] | 2.28 [0.55,4.02] | -21.77 [-28.59,-14.96] |
| 3B | D | RR | N | -20.97 [-28.06,-13.88] | 1.61 [0.20,3.02] | -22.58 [-29.24,-15.92] |
| 3B | D | RR-SS | F | -49.40 [-59.83,-38.96] | -9.61 [-14.46,-4.76] | -39.78 [-48.25,-31.32] |
| 3B | D | RR-SS | N | -45.90 [-55.55,-36.25] | -8.13 [-12.26,-4.01] | -37.77 [-45.87,-29.66] |
| 3B | D | RR-GG | F | -18.55 [-28.78,-8.32] | -2.89 [-6.61,0.83] | -15.66 [-24.50,-6.81] |
| 3B | D | RR-GG | N | -17.61 [-27.37,-7.84] | -2.55 [-6.00,0.89] | -15.05 [-23.51,-6.59] |
| 7B | D | RR | F | -9.01 [-17.03,-0.98] | 2.96 [0.68,5.24] | -11.96 [-19.26,-4.66] |
| 7B | D | RR | N | -10.89 [-18.64,-3.14] | 2.62 [0.66,4.58] | -13.51 [-20.55,-6.47] |
| 7B | D | RR-SS | F | -29.37 [-39.85,-18.89] | -0.07 [-3.04,2.90] | -29.30 [-38.62,-19.98] |
| 7B | D | RR-SS | N | -33.53 [-44.08,-22.99] | -0.67 [-3.63,2.28] | -32.86 [-42.09,-23.63] |
| 7B | D | RR-GG | F | -15.39 [-25.04,-5.74] | -2.28 [-5.46,0.89] | -13.10 [-21.74,-4.47] |
| 7B | D | RR-GG | N | -15.32 [-24.74,-5.90] | -1.41 [-4.19,1.37] | -13.91 [-22.41,-5.41] |
| 3B | L | RR | F | -20.30 [-27.80,-12.79] | 1.75 [0.33,3.16] | -22.04 [-29.16,-14.92] |
| 3B | L | RR | N | -21.10 [-28.32,-13.89] | 1.55 [0.16,2.93] | -22.65 [-29.45,-15.85] |
| 3B | L | RR-SS | F | -47.92 [-58.40,-37.43] | -9.27 [-14.09,-4.46] | -38.64 [-47.18,-30.10] |
| 3B | L | RR-SS | N | -45.83 [-55.57,-36.09] | -7.73 [-12.03,-3.43] | -38.10 [-46.18,-30.03] |
| 3B | L | RR-GG | F | -20.36 [-30.38,-10.34] | -2.82 [-6.20,0.56] | -17.54 [-26.14,-8.94] |
| 3B | L | RR-GG | N | -19.83 [-29.31,-10.34] | -2.42 [-5.48,0.64] | -17.41 [-25.77,-9.05] |
| 7B | L | RR | F | -8.80 [-14.11,-3.49] | 1.75 [0.09,3.40] | -10.55 [-15.20,-5.90] |
| 7B | L | RR | N | -10.55 [-15.47,-5.63] | 1.08 [-0.21,2.36] | -11.63 [-16.13,-7.12] |
| 7B | L | RR-SS | F | -23.59 [-31.12,-16.06] | -1.68 [-4.03,0.67] | -21.91 [-28.69,-15.13] |
| 7B | L | RR-SS | N | -24.26 [-31.64,-16.88] | -2.02 [-4.18,0.14] | -22.24 [-28.88,-15.61] |
| 7B | L | RR-GG | F | -12.37 [-19.27,-5.47] | -0.74 [-2.97,1.50] | -11.63 [-17.83,-5.42] |
| 7B | L | RR-GG | N | -10.62 [-17.05,-4.19] | -0.20 [-2.04,1.64] | -10.42 [-16.49,-4.35] |


## rr-free

**Allowing all tied or capped answers to change grade.** The first three ranges correspond to the levels in [rr-level](ranks.md#rr-level). The last two correspond to the changes in [rr-change](ranks.md#rr-change). Bounds are in signed units. Divide by 1,488 and multiply by 100 to convert to points. The extremes are feasible for each entry separately. The same flagged call need not receive the same grade at the extremes of two different entries.

| Size | Gr. | Rule | F1 | N1 | 4 | Fixed | Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | RR | [-126,-10] | [-114,18] | [-411,-298] | [-401,-172] | [-429,-184] |
| 3B | D | RR-SS | [75,346] | [38,291] | [-579,-387] | [-925,-462] | [-870,-425] |
| 3B | D | RR-GG | [-59,155] | [-76,157] | [-327,-93] | [-482,-34] | [-484,-17] |
| 7B | D | RR | [-202,-86] | [-163,-73] | [-348,-136] | [-262,66] | [-275,27] |
| 7B | D | RR-SS | [-2,274] | [71,330] | [-390,-78] | [-664,-76] | [-720,-149] |
| 7B | D | RR-GG | [-101,168] | [-82,153] | [-340,61] | [-508,162] | [-493,143] |
| 3B | L | RR | [-115,-2] | [-111,17] | [-406,-300] | [-404,-185] | [-423,-189] |
| 3B | L | RR-SS | [61,319] | [39,284] | [-576,-392] | [-895,-453] | [-860,-431] |
| 3B | L | RR-GG | [-71,132] | [-82,142] | [-361,-138] | [-493,-67] | [-503,-56] |
| 7B | L | RR | [-107,-21] | [-68,-11] | [-239,-91] | [-218,16] | [-228,-23] |
| 7B | L | RR-SS | [25,262] | [57,263] | [-276,-29] | [-538,-54] | [-539,-86] |
| 7B | L | RR-GG | [-56,152] | [-50,109] | [-230,47] | [-382,103] | [-339,97] |


## limits-pool

**Pooled bounds on $nS$ in signed units.** Quick uses the bounds $nS\le\min(g_0-D_0,g_1+D_1)$ and $-nS\le\min(g_0+D_0,g_1-D_1)$. Totals gives both $(g,D)$ pairs and Hist. gives both full histograms. The final columns add $k$. For each $[a,b]$, membership lies in $[\mathrm{Net}-b,\mathrm{Net}-a]$.

| Size | Gr. | Lists | Path | Quick | Totals | Hist. | Totals, k | Hist., k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | SS | F | [-178,516] | [-178,516] | [-39,484] | [-122,304] | [-39,304] |
| 3B | D | SS | N | [-205,516] | [-205,516] | [-50,421] | [-183,270] | [-50,270] |
| 3B | D | GG | F | [-156,428] | [-156,428] | [-156,250] | [-156,262] | [-146,230] |
| 3B | D | GG | N | [-175,375] | [-175,375] | [-175,224] | [-175,232] | [-141,215] |
| 3B | D | RR | F | [-18,178] | [-18,178] | [-18,130] | [-18,74] | [-18,74] |
| 3B | D | RR | N | [-32,148] | [-32,148] | [-32,108] | [-32,68] | [-32,68] |
| 7B | D | SS | F | [-145,168] | [-145,168] | [-75,168] | [-134,134] | [-75,115] |
| 7B | D | SS | N | [-164,168] | [-164,168] | [-72,168] | [-132,132] | [-72,114] |
| 7B | D | GG | F | [-140,355] | [-140,355] | [-140,326] | [-140,198] | [-114,198] |
| 7B | D | GG | N | [-144,355] | [-144,355] | [-144,291] | [-144,158] | [-88,158] |
| 7B | D | RR | F | [-75,374] | [-75,374] | [-75,229] | [-75,112] | [-59,112] |
| 7B | D | RR | N | [-87,343] | [-87,343] | [-87,203] | [-87,110] | [-60,110] |
| 3B | L | SS | F | [-191,505] | [-191,505] | [-45,456] | [-122,294] | [-45,294] |
| 3B | L | SS | N | [-193,505] | [-193,505] | [-43,411] | [-164,254] | [-43,254] |
| 3B | L | GG | F | [-155,367] | [-155,367] | [-155,235] | [-155,234] | [-136,227] |
| 3B | L | GG | N | [-175,347] | [-175,347] | [-175,220] | [-175,224] | [-136,220] |
| 3B | L | RR | F | [-20,156] | [-20,156] | [-20,112] | [-20,62] | [-20,62] |
| 3B | L | RR | N | [-27,139] | [-27,139] | [-27,99] | [-27,58] | [-27,58] |
| 7B | L | SS | F | [-189,170] | [-189,170] | [-87,170] | [-154,154] | [-87,122] |
| 7B | L | SS | N | [-202,170] | [-202,170] | [-91,170] | [-136,136] | [-91,113] |
| 7B | L | GG | F | [-118,283] | [-118,283] | [-118,212] | [-118,126] | [-76,126] |
| 7B | L | GG | N | [-94,258] | [-94,258] | [-94,158] | [-86,86] | [-54,86] |
| 7B | L | RR | F | [-59,189] | [-59,189] | [-59,115] | [-59,82] | [-45,82] |
| 7B | L | RR | N | [-60,138] | [-60,138] | [-60,88] | [-60,66] | [-36,66] |


## limits-pair

**Group bounds on $nS$.** Repeat the four disclosures in [limits-pool](ranks.md#limits-pool) within each eight-request group and sum the resulting limits. The last two columns disclose $k$ separately in each of the 186 receipt pairs.

| Size | Gr. | Lists | Path | Net | Totals | Hist. | Totals, k | Hist., k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | SS | F | +445 | [-2,327] | [30,299] | [94,252] | [119,224] |
| 3B | D | SS | N | +371 | [-31,311] | [6,270] | [47,222] | [83,188] |
| 3B | D | GG | F | -14 | [-98,197] | [-49,143] | [-36,133] | [-3,98] |
| 3B | D | GG | N | -50 | [-101,185] | [-55,135] | [-36,125] | [-11,93] |
| 3B | D | RR | F | -290 | [-12,89] | [-7,73] | [1,52] | [12,42] |
| 3B | D | RR | N | -312 | [-25,84] | [-14,63] | [-12,50] | [0,34] |
| 7B | D | SS | F | +303 | [-30,122] | [-18,114] | [11,78] | [20,72] |
| 7B | D | SS | N | +337 | [-37,114] | [-20,107] | [7,78] | [21,70] |
| 7B | D | GG | F | +95 | [-72,190] | [-54,169] | [-13,131] | [0,116] |
| 7B | D | GG | N | +66 | [-74,169] | [-49,148] | [-26,107] | [-5,96] |
| 7B | D | RR | F | -134 | [-52,129] | [-38,107] | [-19,80] | [-4,66] |
| 7B | D | RR | N | -162 | [-56,119] | [-43,96] | [-18,71] | [-5,56] |
| 3B | L | SS | F | +411 | [-7,302] | [24,271] | [88,242] | [116,214] |
| 3B | L | SS | N | +368 | [-20,283] | [11,248] | [56,209] | [94,176] |
| 3B | L | GG | F | +1 | [-78,171] | [-36,125] | [-27,118] | [2,88] |
| 3B | L | GG | N | -19 | [-92,179] | [-41,126] | [-39,121] | [-5,87] |
| 3B | L | RR | F | -302 | [-11,71] | [-6,60] | [0,39] | [7,32] |
| 3B | L | RR | N | -314 | [-20,73] | [-12,58] | [-6,40] | [1,31] |
| 7B | L | SS | F | +220 | [-43,127] | [-26,116] | [-2,82] | [16,76] |
| 7B | L | SS | N | +204 | [-49,120] | [-27,114] | [-9,79] | [8,71] |
| 7B | L | GG | F | +53 | [-61,118] | [-38,93] | [-19,73] | [-4,64] |
| 7B | L | GG | N | +1 | [-43,81] | [-31,71] | [-25,52] | [-11,43] |
| 7B | L | RR | F | -131 | [-37,78] | [-21,65] | [-8,58] | [3,48] |
| 7B | L | RR | N | -157 | [-38,60] | [-25,44] | [-17,40] | [-6,32] |
