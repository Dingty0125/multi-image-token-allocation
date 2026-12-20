# Replacing extra features and changing the visual prefix

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Five contrasts per reader.](#history-effects)
- [Switches in three executions.](#history-repeats)
- [Numerical disagreement and changes of origin.](#history-discrepancy)
- [Correct answers in run III.](#history-levels)
- [When changing one origin gives the same direction in both contexts.](#history-origins)
- [Paths on run III's common gains.](#history-paths)
- [Following the two successful controls on each switch.](#history-probes)
- [Agreement across interventions in run III.](#history-conjunctions)
- [Sensitivity to shared menu items.](#item-groups)
- [How often do M and C return different strings?](#feature-strings)
- [What do the additional selected-image vectors contribute?](#feature-width)
- [Copy either image at fixed positions and weights.](#feature-mirror)
- [When should four occurrences of a feature count as one?](#equal-stages)

## history-effects

**Five contrasts per reader.** Points per 1,488 requests. Signs mark resolved directions and dots mark intervals that include zero. Each grade has its own family. The last column for each grade allows either outcome on tied or capped calls. Positive estimates in the first two rows favor intact extras on the prediction and copies on the other receipt, respectively.

| Model | Comparison | Parsed amount / Est. | Parsed amount / 95% limits | Parsed amount / Sign | Parsed amount / Flags | Literal match / Est. | Literal match / 95% limits | Literal match / Sign | Literal match / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Extra on prediction | +21.57 | [16.17,26.98] | + | [13.64,24.80] | +19.96 | [14.92,25.00] | + | [12.90,23.05] |
|  | Extra on other | +1.61 | [0.10,3.13] | + | [-3.90,5.98] | +1.55 | [-0.01,3.10] | · | [-3.63,5.51] |
|  | Copy attenuation | +6.38 | [3.70,9.07] | + | [0.67,10.75] | +5.98 | [3.48,8.49] | + | [0.54,10.62] |
|  | Fresh core | +4.84 | [2.74,6.94] | + | [2.08,8.33] | +4.50 | [2.41,6.59] | + | [1.75,8.00] |
|  | Prefix origin | -0.24 | [-1.25,0.78] | · | [-2.92,2.69] | +0.27 | [-0.86,1.40] | · | [-2.76,2.86] |
| 7B | Extra on prediction | +18.88 | [14.19,23.58] | + | [12.43,21.30] | +14.05 | [9.76,18.33] | + | [8.87,16.67] |
|  | Extra on other | +3.56 | [1.81,5.31] | + | [-1.68,8.06] | +2.76 | [1.01,4.50] | + | [-1.48,6.59] |
|  | Copy attenuation | +1.81 | [0.39,3.24] | + | [-2.55,7.66] | +2.42 | [0.95,3.89] | + | [-2.22,6.52] |
|  | Fresh core | +2.15 | [0.93,3.37] | + | [-0.54,5.17] | +1.95 | [0.67,3.23] | + | [-0.81,4.23] |
|  | Prefix origin | -0.34 | [-1.00,0.32] | · | [-3.16,3.02] | -0.54 | [-1.31,0.23] | · | [-3.26,2.52] |


## history-repeats

**Switches in three executions.** Each run defines its own corrections and controls. Both counts corrections common to both widths. A switch means the first control alone succeeds at 96 and the second alone at 384. We give counts of requests and distinct receipt pairs and allow either grade on tied or capped calls. Run I records ties only at the first step. The last columns split the change in the net count favoring weights into common gains and entries or departures.

| Model | Grade | Run | Corrections / 96 | Corrections / 384 | Corrections / Both | Sites to weights / n | Sites to weights / Pairs | Sites to weights / Flags | Weights to sites / n | Weights to sites / Pairs | Weights to sites / Flags | Change / Same | Change / In/out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | I | 487 | 380 | 149 | 55 | 37 | [47,60] | 0 | 0 | [0,0] | +183 | +265 |
|  |  | II | 493 | 379 | 147 | 54 | 36 | [40,60] | 0 | 0 | [0,1] | +181 | +267 |
|  |  | III | 492 | 378 | 149 | 55 | 37 | [38,65] | 0 | 0 | [0,1] | +181 | +269 |
| 3B | Lit. | I | 463 | 366 | 141 | 55 | 36 | [47,60] | 0 | 0 | [0,0] | +167 | +249 |
|  |  | II | 465 | 364 | 139 | 56 | 37 | [38,61] | 0 | 0 | [0,1] | +168 | +246 |
|  |  | III | 468 | 361 | 141 | 55 | 37 | [36,67] | 0 | 0 | [0,1] | +165 | +254 |
| 7B | Amt. | I | 456 | 183 | 64 | 10 | 10 | [10,10] | 0 | 0 | [0,1] | +49 | +245 |
|  |  | II | 460 | 184 | 68 | 10 | 10 | [5,25] | 0 | 0 | [0,2] | +54 | +246 |
|  |  | III | 453 | 183 | 66 | 12 | 12 | [5,24] | 0 | 0 | [0,2] | +53 | +248 |
| 7B | Lit. | I | 422 | 178 | 72 | 9 | 9 | [9,10] | 0 | 0 | [0,0] | +51 | +157 |
|  |  | II | 425 | 185 | 74 | 10 | 10 | [4,20] | 0 | 0 | [0,0] | +58 | +154 |
|  |  | III | 422 | 180 | 73 | 10 | 10 | [5,17] | 0 | 0 | [0,2] | +55 | +152 |


## history-discrepancy

**Numerical disagreement and changes of origin.** Each row pools 5,952 comparisons at two widths and both weights, using run III and the predicted orientation. IDs, Text and Value count changes to the generated token sequence, decoded string and parsed value. Each grade partitions the changed strings by which answer is correct. Left and Right mean that side alone.

| Size | Comparison | Changed / IDs | Changed / Text | Changed / Value | Parsed amount / Left | Parsed amount / Right | Parsed amount / Both | Parsed amount / Neither | Literal match / Left | Literal match / Right | Literal match / Both | Literal match / Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Mask U vs. UU | 158 | 158 | 130 | 11 | 22 | 13 | 112 | 14 | 25 | 0 | 119 |
|  | Mask V vs. VV | 208 | 208 | 172 | 20 | 16 | 15 | 157 | 25 | 16 | 0 | 167 |
|  | Mask U vs. mask V | 1966 | 1966 | 1719 | 245 | 287 | 118 | 1316 | 257 | 299 | 0 | 1410 |
|  | UU vs. VV | 1959 | 1959 | 1710 | 251 | 278 | 118 | 1312 | 266 | 288 | 0 | 1405 |
| 7B | Mask U vs. UU | 270 | 270 | 178 | 18 | 19 | 56 | 177 | 33 | 31 | 0 | 206 |
|  | Mask V vs. VV | 268 | 268 | 173 | 17 | 12 | 57 | 182 | 29 | 33 | 0 | 206 |
|  | Mask U vs. mask V | 2883 | 2883 | 2184 | 358 | 321 | 498 | 1706 | 285 | 452 | 0 | 2146 |
|  | UU vs. VV | 2890 | 2890 | 2179 | 358 | 315 | 498 | 1719 | 275 | 448 | 0 | 2167 |


## history-levels

**Correct answers in run III.** Each entry gives the number of correct parsed amounts followed by the number of literal matches on the same 1,488 requests. The predicted image receives total weight 192 or 336. The masked and gathered rows both expose 60 sites at $K=96$ and 240 at $K=384$. Masks leave the original prefix length intact. Rows with a copy and a mask change features before prefill and hide the replaced positions from the question.

| Prefix | 3B, 96 / w=0 | 3B, 96 / w=1 | 3B, 384 / w=0 | 3B, 384 / w=1 | 7B, 96 / w=0 | 7B, 96 / w=1 | 7B, 384 / w=0 | 7B, 384 / w=1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U intact | 327/290 | 421/380 | 761/683 | 1099/1021 | 410/247 | 477/311 | 881/546 | 957/600 |
| V intact | 730/633 | 795/734 | 663/573 | 1099/1002 | 801/545 | 819/631 | 813/486 | 993/655 |
| U copied | 417/359 | 446/405 | 916/825 | 1131/1051 | 524/349 | 523/359 | 957/557 | 1054/657 |
| V copied | 388/318 | 453/408 | 692/599 | 1065/976 | 468/292 | 504/349 | 822/455 | 1001/592 |
| U rotated | 339/300 | 423/379 | 780/702 | 1096/1014 | 414/249 | 495/327 | 882/552 | 1005/632 |
| V rotated | 646/552 | 732/678 | 645/563 | 1072/973 | 756/524 | 788/579 | 835/490 | 1007/649 |
| U new ranks | 370/330 | 447/411 | 792/715 | 1097/1021 | 404/248 | 486/308 | 879/546 | 955/591 |
| V new ranks | 643/528 | 714/629 | 658/572 | 1107/1009 | 736/459 | 782/557 | 821/491 | 1005/666 |
| U masked | 391/324 | 432/379 | 790/690 | 1071/989 | 495/279 | 506/310 | 925/493 | 1001/583 |
| V masked | 389/326 | 456/411 | 771/667 | 1110/1020 | 489/299 | 533/371 | 841/503 | 1027/659 |
| U copied, masked | 395/337 | 448/407 | 870/771 | 1115/1036 | 511/334 | 521/360 | 881/517 | 1018/638 |
| V copied, masked | 369/308 | 423/383 | 737/634 | 1089/990 | 483/305 | 515/369 | 825/441 | 1038/590 |
| UU gathered | 392/324 | 434/381 | 792/692 | 1077/996 | 495/280 | 504/309 | 925/487 | 1004/587 |
| UV gathered | 396/329 | 436/381 | 795/694 | 1073/991 | 494/283 | 510/316 | 911/521 | 1010/620 |
| VU gathered | 389/325 | 454/409 | 768/666 | 1108/1017 | 484/280 | 536/351 | 876/482 | 1025/617 |
| VV gathered | 391/327 | 457/411 | 764/659 | 1110/1018 | 491/306 | 533/371 | 836/500 | 1025/659 |
| F fresh | 393/325 | 441/401 | 770/672 | 1105/1024 | 496/334 | 517/389 | 854/519 | 996/649 |


## history-origins

**When changing one origin gives the same direction in both contexts.** Count the four patterns $1100$, $0011$, $1010$, $0101$ for $(UU,UV,VU,VV)$ in order. Swap counts the pattern. Agree also requires the two masked grades to equal $UU$ and $VV$, respectively. All covers every request. Both covers run III's common corrections. Each cell gives observed counts with the clear subset in parentheses for parsed amounts. The three markers move together.

| Model | Set | n | K | w | Visual U / Swap | Visual U / Agree | Visual V / Swap | Visual V / Agree | Markers U / Swap | Markers U / Agree | Markers V / Swap | Markers V / Agree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | All | 1488 | 96 | 0 | 46 (30) | 44 (29) | 42 (33) | 42 (30) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 96 | 1 | 33 (26) | 31 (25) | 53 (45) | 53 (45) | 0 (0) | 0 (0) | 1 (1) | 1 (1) |
|  |  |  | 384 | 0 | 104 (83) | 100 (77) | 79 (63) | 77 (60) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 384 | 1 | 48 (37) | 47 (37) | 80 (66) | 78 (63) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| 3B | Both | 149 | 96 | 0 | 3 (1) | 3 (1) | 8 (5) | 8 (5) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 96 | 1 | 2 (2) | 2 (2) | 7 (5) | 7 (5) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 384 | 0 | 10 (6) | 10 (6) | 9 (5) | 9 (4) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 384 | 1 | 1 (0) | 0 (0) | 18 (12) | 18 (11) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| 7B | All | 1488 | 96 | 0 | 43 (28) | 43 (27) | 36 (21) | 36 (20) | 4 (1) | 4 (1) | 0 (0) | 0 (0) |
|  |  |  | 96 | 1 | 32 (25) | 31 (23) | 57 (40) | 56 (35) | 1 (1) | 1 (1) | 1 (0) | 0 (0) |
|  |  |  | 384 | 0 | 90 (58) | 89 (54) | 49 (32) | 49 (31) | 6 (4) | 6 (4) | 2 (1) | 2 (1) |
|  |  |  | 384 | 1 | 50 (36) | 49 (34) | 64 (42) | 62 (39) | 6 (4) | 5 (3) | 8 (6) | 8 (6) |
| 7B | Both | 66 | 96 | 0 | 1 (1) | 1 (1) | 3 (1) | 3 (1) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 96 | 1 | 0 (0) | 0 (0) | 4 (2) | 4 (1) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 384 | 0 | 5 (2) | 5 (1) | 8 (4) | 8 (3) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
|  |  |  | 384 | 1 | 0 (0) | 0 (0) | 13 (8) | 12 (7) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |


## history-paths

**Paths on run III's common gains.** Signed sums in units of one correct answer. $\Delta$ means 384 minus 96. Columns 1--7 follow the five feature contrasts in Section G.1. Visual and marker terms sum to Hist., which with Wt. gives terms 3--5. The final column compares the copies on the same intact gains.

| Model | Grade | K | M−C | From M to C through the fresh core / 1 | From M to C through the fresh core / 2 | From M to C through the fresh core / 3 | From M to C through the fresh core / 4 | From M to C through the fresh core / 5 | From M to C through the fresh core / 6 | From M to C through the fresh core / 7 | Compact prefix / Hist. | Compact prefix / Vis. | Compact prefix / Mark. | Compact prefix / Wt. | Copies / $M_D−C_A$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | 96 | -97 | -6 | -1 | -1 | +7 | -8 | +1 | -89 | -5.5 | -5.5 | 0 | +3.5 | +7 |
|  |  | 384 | +84 | +1 | 0 | -13 | +79 | +2 | 0 | +15 | -9 | -8 | -1 | +77 | +93 |
|  |  | Δ | +181 | +7 | +1 | -12 | +72 | +10 | -1 | +104 | -3.5 | -2.5 | -1 | +73.5 | +86 |
| 3B | Lit. | 96 | -81 | 0 | -1 | -4 | +15 | -13 | +2 | -80 | -11.5 | -11.5 | 0 | +9.5 | +16 |
|  |  | 384 | +84 | 0 | -1 | -13 | +82 | +2 | -2 | +16 | -7.5 | -7.75 | +0.25 | +78.5 | +92 |
|  |  | Δ | +165 | 0 | 0 | -9 | +67 | +15 | -4 | +96 | +4 | +3.75 | +0.25 | +69 | +76 |
| 7B | Amt. | 96 | -44 | 0 | 0 | -1 | 0 | +1 | 0 | -44 | -3 | -3.25 | +0.25 | +3 | -1 |
|  |  | 384 | +9 | -15 | 0 | -17 | +32 | +1 | 0 | +8 | -8 | -8.75 | +0.75 | +24 | +25 |
|  |  | Δ | +53 | -15 | 0 | -16 | +32 | 0 | 0 | +52 | -5 | -5.5 | +0.5 | +21 | +26 |
| 7B | Lit. | 96 | -43 | +1 | 0 | -8 | +5 | -1 | +1 | -41 | -9.5 | -6 | -3.5 | +5.5 | 0 |
|  |  | 384 | +12 | -6 | 0 | -23 | +34 | +3 | -1 | +5 | -17.5 | -8 | -9.5 | +31.5 | +19 |
|  |  | Δ | +55 | -7 | 0 | -15 | +29 | +4 | -2 | +46 | -8 | -2 | -6 | +26 | +19 |


## history-probes

**Following the two successful controls on each switch.** Each selection uses the parsed amounts in its source run. Every measurement in the last seven columns uses run III, including Intact. We count successes at *both* widths on the arm indicated by the arrow, with the corresponding weight unchanged. Each cell gives the observed count with its clear subset in parentheses. An empty selection has a dash. Neither agreement with the other two controls nor a switch in the new execution is required.

| Model | Source | Switch | n | Intact | Copy | Rotate | Ranks | Mask | Gather | Fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | I | C→ M | 55 | 55 (47) | 9 (8) | 36 (31) | 21 (17) | 13 (10) | 13 (10) | 9 (7) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |
|  | II | C→ M | 54 | 54 (40) | 9 (9) | 35 (26) | 22 (17) | 13 (11) | 13 (11) | 9 (7) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |
|  | III | C→ M | 55 | 55 (38) | 10 (7) | 34 (24) | 23 (15) | 14 (9) | 14 (9) | 10 (5) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |
| 7B | I | C→ M | 10 | 10 (8) | 2 (2) | 5 (5) | 3 (2) | 2 (2) | 2 (2) | 2 (2) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |
|  | II | C→ M | 10 | 10 (4) | 1 (0) | 5 (2) | 2 (0) | 1 (0) | 1 (0) | 1 (0) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |
|  | III | C→ M | 12 | 12 (5) | 2 (2) | 7 (3) | 3 (2) | 2 (2) | 2 (2) | 2 (2) |
|  |  | M→ C | 0 | — | — | — | — | — | — | — |


## history-conjunctions

**Agreement across interventions in run III.** For Prefix, only the named origin succeeds with both mask and gather. Direct requires success intact and rotated but failure copied, masked and on the fresh core. Reverse interchanges outcomes. Parsed counts include each request once per column, with clear counts in parentheses.

| Model | Set | n | Prefix / U | Prefix / V | Predicted extras / Direct | Predicted extras / Reverse | Other extras / Direct | Other extras / Reverse | Either set of extras / Direct | Either set of extras / Reverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | All | 1488 | 207 (164) | 218 (180) | 332 (255) | 77 (45) | 103 (84) | 195 (155) | 401 (319) | 251 (193) |
|  | Both | 149 | 13 (8) | 37 (23) | 81 (51) | 8 (3) | 1 (0) | 64 (49) | 82 (51) | 66 (50) |
|  | C→ M | 55 | 8 (2) | 11 (7) | 35 (21) | 2 (0) | 0 (0) | 13 (8) | 35 (21) | 14 (8) |
|  | M→ C | 0 | — | — | — | — | — | — | — | — |
| 7B | All | 1488 | 282 (216) | 235 (175) | 293 (234) | 50 (22) | 53 (31) | 160 (111) | 331 (256) | 201 (128) |
|  | Both | 66 | 11 (4) | 25 (11) | 36 (21) | 6 (3) | 2 (1) | 30 (17) | 38 (22) | 32 (17) |
|  | C→ M | 12 | 2 (2) | 3 (1) | 6 (1) | 2 (0) | 0 (0) | 2 (0) | 6 (1) | 2 (0) |
|  | M→ C | 0 | — | — | — | — | — | — | — | — |


## item-groups

**Sensitivity to shared menu items.** Net is the overall lead of M over C at 384 sites and $D$ its lead on gains. Gains lists the count at 384 followed by the number in common with 96. Sw. lists exclusive switches on common gains from C to M and from M to C. Erase gives the fewest whole components to drop to tie or reverse Net, $D$ and the difference of the switch counts on the full panel. A dash means no such deletion leaves any pair. Other columns count requests.

| Size | Grade | Run | All 186 pairs / Net | All 186 pairs / D | All 186 pairs / Gains | All 186 pairs / Sw. | Outside largest (108) / Net | Outside largest (108) / D | Outside largest (108) / Gains | Outside largest (108) / Sw. | Isolated (67) / Net | Isolated (67) / D | Isolated (67) / Gains | Isolated (67) / Sw. | All / Erase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | I | +438 | +140 | 380/149 | 55/0 | +254 | +79 | 201/81 | 36/0 | +151 | +50 | 131/55 | 27/0 | 66/41/22 |
|  |  | II | +431 | +136 | 379/147 | 54/0 | +252 | +81 | 204/81 | 37/0 | +150 | +51 | 133/55 | 28/0 | 66/42/21 |
|  |  | III | +436 | +139 | 378/149 | 55/0 | +254 | +80 | 205/82 | 39/0 | +152 | +51 | 133/56 | 28/0 | 66/42/22 |
|  | Lit. | I | +450 | +145 | 366/141 | 55/0 | +268 | +82 | 190/76 | 35/0 | +168 | +57 | 129/51 | 26/0 | 65/43/20 |
|  |  | II | +444 | +143 | 364/139 | 56/0 | +267 | +85 | 193/77 | 38/0 | +167 | +60 | 132/52 | 29/0 | 65/42/21 |
|  |  | III | +448 | +143 | 361/141 | 55/0 | +269 | +83 | 192/77 | 38/0 | +167 | +56 | 129/52 | 28/0 | 65/41/21 |
| 7B | Amt. | I | +143 | -20 | 183/64 | 10/0 | +116 | -1 | 87/37 | 5/0 | +75 | +3 | 52/23 | 3/0 | 53/2/6 |
|  |  | II | +144 | -15 | 184/68 | 10/0 | +118 | +1 | 89/40 | 5/0 | +76 | +2 | 53/25 | 2/0 | 55/1/5 |
|  |  | III | +144 | -16 | 183/66 | 12/0 | +117 | 0 | 87/39 | 6/0 | +77 | +3 | 51/24 | 3/0 | 55/1/6 |
|  | Lit. | I | +122 | -19 | 178/72 | 9/0 | +89 | -2 | 114/55 | 7/0 | +62 | -1 | 68/34 | 2/0 | 29/2/7 |
|  |  | II | +128 | -13 | 185/74 | 10/0 | +94 | -1 | 117/54 | 8/0 | +65 | 0 | 70/33 | 2/0 | 34/2/7 |
|  |  | III | +114 | -18 | 180/73 | 10/0 | +86 | -2 | 118/56 | 8/0 | +63 | -1 | 68/35 | 2/0 | 31/2/7 |


## feature-strings

**How often do M and C return different strings?** Count all 1,488 requests within each run, then just its common gains. Each entry shows 96 followed by 384. Among unequal strings, the first four grade columns separate the outcomes under parsed scoring. The last two columns count unequal strings after restricting to each grade's common gains.

| Size | Run | All requests / Different | All requests / M only | All requests / C only | All requests / Both right | All requests / Both wrong | Common gains / Amount | Common gains / Literal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | I | 1043/820 | 59/490 | 359/52 | 43/60 | 582/218 | 119/115 | 112/109 |
|  | II | 1041/814 | 57/483 | 356/52 | 43/62 | 585/217 | 117/112 | 111/105 |
|  | III | 1047/815 | 55/489 | 364/53 | 43/60 | 585/213 | 116/114 | 109/107 |
| 7B | I | 1149/984 | 71/270 | 390/127 | 130/244 | 558/343 | 54/55 | 58/61 |
|  | II | 1145/982 | 71/271 | 392/127 | 125/241 | 557/343 | 57/60 | 59/61 |
|  | III | 1148/989 | 66/269 | 390/125 | 132/246 | 560/349 | 55/58 | 57/60 |


## feature-width

**What do the additional selected-image vectors contribute?** Compare C and O with their own copies on all requests. Each $+/-$ entry gives successes exclusive to the intact and copied version. Net subtracts the second from the first. Drop subtracts the 384-site net from the 96-site net. The three final columns give ranges for this drop when any tied or capped call can take either grade. The scopes are defined in the receipt item groups in Section F.4.

| Size | Grade | Arm | 96 sites / +/- | 96 sites / Net | 384 sites / +/- | 384 sites / Net | Drop | Flag range for drop / Full | Flag range for drop / Outside | Flag range for drop / Isolated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | C | 370/28 | +342 | 59/88 | -29 | +371 | [101,555] | [58,311] | [22,176] |
|  |  | O | 387/45 | +342 | 84/50 | +34 | +308 | [107,447] | [59,244] | [17,127] |
|  | Lit. | C | 347/32 | +315 | 53/79 | -26 | +341 | [81,535] | [49,302] | [11,165] |
|  |  | O | 371/45 | +326 | 82/56 | +26 | +300 | [103,443] | [60,245] | [16,126] |
| 7B | Amt. | C | 373/40 | +333 | 54/63 | -9 | +342 | [21,584] | [71,351] | [60,227] |
|  |  | O | 356/41 | +315 | 58/66 | -8 | +323 | [40,557] | [80,340] | [72,224] |
|  | Lit. | C | 302/49 | +253 | 84/53 | +31 | +222 | [-85,478] | [5,285] | [6,173] |
|  |  | O | 324/42 | +282 | 119/56 | +63 | +219 | [-66,451] | [23,283] | [22,174] |


## feature-mirror

**Copy either image at fixed positions and weights.** Counts of correct answers for the untouched baseline B, the selected copy S and the reversed copy R (the reversed orientation). The ranges vary flagged grades. $S-B$ and $S-R$ use different comparisons. The final column gives the smallest lower endpoint for $S-R$ across the four prompt roles on the full panel.

| Size | Grade | K | Correct / B | Correct / S | Correct / R | Against B / S-B | Against B / Flags | Against R / S/R only | Against R / S-R | Against R / Flags | Against R / Min. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | 96 | 327 | 417 | 38 | +90 | [-38,243] | 387/8 | +379 | [219,520] | +42 |
|  |  | 384 | 761 | 916 | 330 | +155 | [96,194] | 641/55 | +586 | [517,617] | +99 |
|  | Lit. | 96 | 290 | 359 | 27 | +69 | [-61,220] | 336/4 | +332 | [173,474] | +36 |
|  |  | 384 | 683 | 825 | 286 | +142 | [81,179] | 585/46 | +539 | [467,567] | +94 |
| 7B | Amt. | 96 | 410 | 524 | 44 | +114 | [-57,241] | 488/8 | +480 | [278,588] | +59 |
|  |  | 384 | 881 | 957 | 367 | +76 | [-72,198] | 615/25 | +590 | [399,670] | +74 |
|  | Lit. | 96 | 247 | 349 | 23 | +102 | [-69,229] | 332/6 | +326 | [128,438] | +6 |
|  |  | 384 | 546 | 557 | 203 | +11 | [-134,136] | 394/40 | +354 | [175,446] | -9 |


## equal-stages

**When should four occurrences of a feature count as one?** Use all 1,488 requests and the predicted orientation. Compare all copies visible (A) with the same cache after masking (D) and a fresh short prefix (F). U keeps the original vectors. A/D counts successes unique to one of the two readings. Clear excludes ties and caps in that comparison. Pairs counts receipt pairs with any such grade change before exclusions. The two Flags columns bound the signed differences A minus D and 0100 minus 1011 under regrading. In 0101, A and F succeed while U and D fail.

| Size | Grade | w | K | Correct / U | Correct / A | Correct / D | Correct / F | Only A or only D / A/D | Only A or only D / Clear | Only A or only D / Pairs | Only A or only D / Flags | Joint grades in order UADF / 0100/1011 | Joint grades in order UADF / Flags | Joint grades in order UADF / 0101 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | Amt. | 0 | 96 | 327 | 417 | 395 | 393 | 33/11 | 17/9 | 28 | [-154,167] | 23/0 | [-5,156] | 8 |
|  |  |  | 384 | 761 | 916 | 870 | 770 | 88/42 | 68/35 | 79 | [-13,87] | 33/8 | [5,46] | 8 |
|  |  | 1 | 96 | 421 | 446 | 448 | 441 | 9/11 | 3/5 | 16 | [-174,150] | 3/4 | [-43,136] | 1 |
|  |  |  | 384 | 1099 | 1131 | 1115 | 1105 | 26/10 | 16/5 | 30 | [-25,50] | 3/2 | [-12,16] | 3 |
|  | Lit. | 0 | 96 | 290 | 359 | 337 | 325 | 33/11 | 20/8 | 31 | [-153,168] | 19/0 | [-4,157] | 6 |
|  |  |  | 384 | 683 | 825 | 771 | 672 | 88/34 | 68/29 | 77 | [-9,91] | 34/6 | [16,54] | 7 |
|  |  | 1 | 96 | 380 | 405 | 407 | 401 | 10/12 | 4/6 | 18 | [-170,154] | 2/4 | [-34,138] | 1 |
|  |  |  | 384 | 1021 | 1051 | 1036 | 1024 | 26/11 | 15/5 | 32 | [-27,48] | 3/2 | [-9,19] | 4 |
| 7B | Amt. | 0 | 96 | 410 | 524 | 511 | 496 | 26/13 | 17/8 | 34 | [-158,146] | 15/3 | [-24,118] | 0 |
|  |  |  | 384 | 881 | 957 | 881 | 854 | 101/25 | 72/16 | 100 | [-79,204] | 32/7 | [-29,94] | 6 |
|  |  | 1 | 96 | 477 | 523 | 521 | 517 | 11/9 | 5/4 | 19 | [-140,143] | 7/6 | [-29,115] | 0 |
|  |  |  | 384 | 957 | 1054 | 1018 | 996 | 64/28 | 47/17 | 73 | [-77,150] | 24/5 | [-34,64] | 12 |
|  | Lit. | 0 | 96 | 247 | 349 | 334 | 334 | 40/25 | 19/11 | 49 | [-156,148] | 23/5 | [-6,139] | 3 |
|  |  |  | 384 | 546 | 557 | 517 | 519 | 79/39 | 52/22 | 100 | [-116,167] | 26/11 | [-13,105] | 9 |
|  |  | 1 | 96 | 311 | 359 | 360 | 389 | 14/15 | 9/6 | 27 | [-144,139] | 6/9 | [-20,122] | 2 |
|  |  |  | 384 | 600 | 657 | 638 | 649 | 51/32 | 30/11 | 71 | [-93,134] | 15/8 | [-15,86] | 10 |
