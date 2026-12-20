# Agreement, linked responses and additional readings

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Which grades are missing at fixed nominal prefix weights?](#anchor-missing)
- [Identical observed grades and identical totals for the missing anchors permit opposite winners.](#anchor-cases)
- [Replaying the opposite allocation.](#anchor-reverse)
- [How many additional grades can matter?](#anchor-main)
- [Where does the lead at Q come from?](#agreement-levels)
- [Summaries on photo gains.](#agreement-margins)
- [What the summaries force.](#agreement-bounds)
- [Sensitivity to ties and truncation.](#agreement-flags)
- [The same four photo panels give opposite rankings.](#pool-order)
- [Which answers would a replacement lose?](#pool-losses)
- [Does balancing just the allocator's prefix help?](#eight-family)
- [Equal minus skewed nominal prefix totals at fixed sites and suffix rule.](#eight-prefix)
- [All eight readings on the four photo panels.](#eight-choices)
- [Which reading wins at each value of a retained correction?](#eight-frontier)
- [Change the reference while holding both candidates fixed.](#eight-mix)
- [How far does the comparison move?](#eight-shift)

## anchor-missing

**Which grades are missing at fixed nominal prefix weights?** For each panel in [prefix-pairs](queries.md#prefix-pairs), $n$ records supply both rows. Grade requests count the minima for the signed total $H$, both separate recoveries or gain $G$. Union counts records needed for either signed total. Low and High bound $H$ sharply with independent unknown grades. $D$ uses ordinary corrections. $A^\pm$ bound additional credit of either sign. All are in points over the full panel. Retaining strictly more than $100\tau$ percent of ordinary gain credit in both new profiles guarantees C leads in this row. Use unrounded thresholds. A value at or above 100 gives no guarantee.

| Panel | n | Pair | Read | Grade requests / H | Grade requests / Both | Grade requests / G | Range / Low | Range / High | Original corrections and additions / D | Original corrections and additions / $A^+$ | Original corrections and additions / $A^-$ | Original corrections and additions / 100τ | Union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar 18 | 1088 | QP | 101 | 107 | 193 | 411 | -2.57 | 7.26 | -0.74 | 5.70 | 0.28 | 141.22 | 283 |
|  |  | PQ | 010 | 199 | 707 | 751 | -4.87 | 13.42 | -1.01 | 10.57 | 1.01 | 179.39 |  |
| Single 18 | 628 | QP | 101 | 58 | 114 | 254 | -3.82 | 5.41 | -2.23 | 3.98 | 0.16 | 112.64 | 151 |
|  |  | PQ | 010 | 105 | 384 | 426 | -4.14 | 12.58 | -1.27 | 10.35 | 0.64 | 165.52 |  |
| Familiar 22 | 1088 | QP | 101 | 107 | 194 | 412 | -2.57 | 7.26 | -0.64 | 5.70 | 0.37 | 141.98 | 282 |
|  |  | PQ | 010 | 199 | 707 | 751 | -4.87 | 13.42 | -1.10 | 10.57 | 0.92 | 178.63 |  |
| Single 22 | 628 | QP | 101 | 60 | 115 | 254 | -3.82 | 5.73 | -2.07 | 4.14 | 0.16 | 114.77 | 153 |
|  |  | PQ | 010 | 106 | 384 | 426 | -4.14 | 12.74 | -1.11 | 10.35 | 0.64 | 165.91 |  |
| Old photos 3B | 1088 | QP | 101 | 162 | 291 | 566 | -4.14 | 10.75 | 2.67 | 4.14 | 0.18 | 128.57 | 307 |
|  |  | PQ | 010 | 232 | 672 | 729 | -6.16 | 15.17 | 1.75 | 7.72 | 0.46 | 139.77 |  |
| Old photos 7B | 1088 | QP | 101 | 105 | 190 | 409 | -2.67 | 6.99 | -0.64 | 5.33 | 0.37 | 138.06 | 278 |
|  |  | PQ | 010 | 200 | 708 | 757 | -5.06 | 13.33 | -0.92 | 10.29 | 1.10 | 176.12 |  |
| Receipts 3B | 288 | QP | 101 | 45 | 96 | 152 | -11.11 | 4.51 | -7.29 | 1.39 | 0.69 | 83.33 | 99 |
|  |  | PQ | 010 | 81 | 206 | 232 | -7.99 | 20.14 | -2.08 | 14.24 | 0.00 | 134.31 |  |
| Receipts 7B | 288 | QP | 101 | 41 | 52 | 118 | -7.64 | 6.60 | -3.12 | 3.12 | 1.04 | 100.00 | 67 |
|  |  | PQ | 010 | 40 | 194 | 212 | -5.21 | 8.68 | -1.74 | 5.90 | 0.69 | 125.53 |  |
| Pages 7B A | 834 | QP | 101 | 233 | 253 | 479 | -14.24 | 0.96 | -13.45 | 0.53 | 0.36 | 29.10 | 288 |
|  |  | PQ | 010 | 252 | 637 | 656 | -14.72 | 3.20 | -12.32 | 2.52 | 1.72 | 46.23 |  |
| Pages Smol A | 834 | QP | 101 | 258 | 277 | 827 | -15.24 | 1.00 | -13.27 | 0.56 | 1.54 | 34.23 | 313 |
|  |  | PQ | 010 | 243 | 427 | 461 | -14.39 | 2.83 | -10.65 | 1.23 | 2.14 | 51.28 |  |
| Pages 7B E | 834 | QP | 101 | 170 | 188 | 479 | -17.42 | 0.56 | -16.77 | 0.26 | 0.36 | 21.45 | 209 |
|  |  | PQ | 010 | 183 | 501 | 523 | -17.61 | 3.01 | -16.02 | 2.24 | 0.82 | 34.43 |  |
| Pages Smol E | 834 | QP | 101 | 41 | 42 | 827 | -5.38 | 0.53 | -0.69 | 0.53 | 4.69 | 77.74 | 42 |
|  |  | PQ | 010 | 5 | 10 | 11 | -0.79 | 0.00 | -0.69 | 0.00 | 0.10 | 7.07 |  |


## anchor-cases

**Identical observed grades and identical totals for the missing anchors permit opposite winners.** Hypothetical completions on the paired photos. Affected counts requests joining or leaving either gain set. Shared counts original gains remaining in both. Correct and Gains count successes of the missing anchors and sizes of the new gain sets. Each pair gives the balanced then skewed profile. The last columns give M minus C in counts for two completions of each row.

| Panel | Change | Affected | Shared | Correct 101,010 | Gains | Completion I | Completion II |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Add | 21 | 131 | (760,665) | (140,143) | (-8,-11) | (+1,+1) |
|  | Drop | 12 | 119 | (739,689) | (119,119) | (-8,-11) | (+4,+1) |
| Single | Add | 24 | 87 | (441,365) | (102,96) | (-14,-8) | (+1,+1) |
|  | Drop | 16 | 71 | (410,390) | (71,71) | (-14,-8) | (+1,+1) |


## anchor-reverse

**Replaying the opposite allocation.** We withhold the grade of O pointing away from the original prediction. The six initial grades include the two ordinary anchors. Same requests the withheld grade for PP and QQ, Cross for QP and PQ. Any counts their union in records. Inputs counts photo requests or distinct document inputs in that union. Only counts records needed for just one of the two tasks. Each row uses the original grade and grouping, with tied and capped calls as observed. $G'$ uses all reversed grades and gives one-way gains in points. The final four columns give M minus C on those gains in points over the full panel. Requesting only Any grades gives all four results exactly. A and E denote ANLS and string grades.

| Panel | n | Active / Same | Active / Cross | Active / Any | Active / Inputs | Only / Same | Only / Cross | G' | Signed recovery on one-way gains / PP | Signed recovery on one-way gains / QQ | Signed recovery on one-way gains / QP | Signed recovery on one-way gains / PQ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar 18 | 1088 | 115 | 92 | 115 | 115 | 23 | 0 | 11.03 | -4.69 | 3.86 | -0.28 | -0.55 |
| Single 18 | 628 | 71 | 56 | 72 | 72 | 16 | 1 | 12.74 | -6.69 | 3.34 | -2.23 | -1.11 |
| Pages 7B A | 834 | 237 | 238 | 239 | 238 | 1 | 2 | 15.53 | -11.11 | -10.97 | -11.51 | -10.57 |
| Pages Smol A | 834 | 220 | 222 | 223 | 223 | 1 | 3 | 16.63 | -10.30 | -9.66 | -11.19 | -8.77 |
| Pages 7B E | 834 | 184 | 182 | 184 | 183 | 2 | 0 | 19.32 | -15.25 | -14.95 | -15.34 | -14.86 |
| Pages Smol E | 834 | 4 | 4 | 4 | 4 | 0 | 0 | 0.74 | -0.69 | -0.69 | -0.69 | -0.69 |


## anchor-main

**How many additional grades can matter?** Minimum lookups for signed differences after six grades per record. Fixed uses two missing anchors ($2n$ possible grades). Reverse replays one measured allocation ($n$ grades). Photos use 18 rows, pages ANLS.

| Sample | n | Fixed / Grades | Fixed / % | Reverse / Grades | Reverse / % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 306 | 14.1 | 115 | 10.6 |
| Single | 628 | 163 | 13.0 | 72 | 11.5 |
| Pages 7B | 834 | 485 | 29.1 | 239 | 28.7 |
| Pages Smol | 834 | 501 | 30.0 | 223 | 26.7 |


## agreement-levels

**Where does the lead at Q come from?** Split ordinary gains by whether counts alone and suffix weights alone pass the same threshold. PP and QQ give M minus C at the visual and user-text starts. $D$ is QQ minus PP. The two blocks on the right add to the first. The photo entries count requests. U, N, A and X are the four wordings on the same pairs in Section E.5. The last four rows give points over all 173 components of the original two-page sample, with $n$ reference records. Smol denotes SmolVLM2. We retain punctuation. Differences and sums precede rounding.

| Panel | n | All gains / G | All gains / PP | All gains / QQ | All gains / D | Agree E / Mass | Agree E / PP | Agree E / QQ | Agree E / D<sub>E</sub> | Differ L / Mass | Differ L / PP | Differ L / QQ | Differ L / D<sub>L</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 131 | -59 | +40 | +99 | 89 | -45 | +43 | +88 | 42 | -14 | -3 | +11 |
| Single | 628 | 87 | -45 | +23 | +68 | 55 | -27 | +23 | +50 | 32 | -18 | 0 | +18 |
| Two cues | 1808 | 226 | -84 | +74 | +158 | 150 | -55 | +80 | +135 | 76 | -29 | -6 | +23 |
| U | 696 | 78 | -28 | +23 | +51 | 50 | -23 | +21 | +44 | 28 | -5 | +2 | +7 |
| N | 696 | 84 | -29 | +23 | +52 | 46 | -21 | +18 | +39 | 38 | -8 | +5 | +13 |
| A | 696 | 60 | -26 | +11 | +37 | 38 | -15 | +13 | +28 | 22 | -11 | -2 | +9 |
| X | 696 | 90 | -28 | +26 | +54 | 56 | -22 | +21 | +43 | 34 | -6 | +5 | +11 |
| 7B ANLS | 834 | 18.222 | -12.985 | -12.781 | 0.204 | 3.915 | -0.642 | -0.212 | 0.429 | 14.306 | -12.343 | -12.569 | -0.226 |
| 7B exact | 834 | 21.015 | -16.504 | -16.279 | 0.225 | 3.653 | -0.360 | -0.650 | -0.291 | 17.362 | -16.144 | -15.628 | 0.516 |
| Smol ANLS | 834 | 19.327 | -12.407 | -11.512 | 0.895 | 5.182 | -0.949 | -0.332 | 0.617 | 14.146 | -11.458 | -11.180 | 0.278 |
| Smol exact | 834 | 0.743 | -0.690 | -0.690 | 0.000 | 0.053 | 0.000 | 0.000 | 0.000 | 0.690 | -0.690 | -0.690 | 0.000 |


## agreement-margins

**Summaries on photo gains.** Capital letters count passes of $k,s,v,w$ on the $G$ ordinary gains. Juxtaposition denotes intersection. $V_L$ and $W_L$ count passes of 011 and 110 where the isolated changes disagree. The column $K$ here counts successful readings of 100. All panels use the same budget of 288 sites.

| Panel | G | Totals / K | Totals / S | Totals / V | Totals / W | Pair intersections / KS | Pair intersections / KV | Pair intersections / SV | Pair intersections / KW | Pair intersections / SW | Pair intersections / VW | On L / V<sub>L</sub> | On L / W<sub>L</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 131 | 106 | 98 | 47 | 58 | 81 | 37 | 42 | 55 | 37 | 16 | 11 | 20 |
| Single | 87 | 71 | 57 | 26 | 34 | 48 | 23 | 24 | 31 | 22 | 12 | 5 | 9 |
| Two cues | 226 | 175 | 153 | 91 | 79 | 126 | 70 | 82 | 75 | 46 | 31 | 20 | 33 |
| U | 78 | 57 | 53 | 29 | 30 | 41 | 18 | 23 | 27 | 19 | 11 | 11 | 10 |
| N | 84 | 61 | 57 | 32 | 34 | 40 | 19 | 26 | 32 | 22 | 13 | 13 | 12 |
| A | 60 | 48 | 38 | 22 | 27 | 32 | 15 | 20 | 25 | 17 | 8 | 5 | 8 |
| X | 90 | 62 | 62 | 34 | 36 | 45 | 22 | 31 | 34 | 24 | 14 | 11 | 12 |


## agreement-bounds

**What the summaries force.** Sharp individual count ranges with $G$ and the four totals, then adding $r$ (size of $L$), then all six pair intersections in [agreement-margins](agreement.md#agreement-margins). Seen uses the linked records. $Q_L$ is M minus C at the question start on $L$. Intermediate integers can be unattainable.

| Panel | D | r | Shift on agreement, $D_E$ / Totals | Shift on agreement, $D_E$ / With r | Shift on agreement, $D_E$ / Six pairs | Shift on agreement, $D_E$ / Seen | QQ on disagreement, $Q_L$ / Totals | QQ on disagreement, $Q_L$ / With r | QQ on disagreement, $Q_L$ / Six pairs | QQ on disagreement, $Q_L$ / Seen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | +99 | 42 | [41,146] | [57,141] | [80,96] | +88 | [-33,25] | [-25,17] | [-7,-1] | -3 |
| Single | +68 | 32 | [22,94] | [36,94] | [46,56] | +50 | [-24,16] | [-23,9] | [-6,0] | 0 |
| Two cues | +158 | 76 | [34,237] | [82,234] | [123,149] | +135 | [-50,51] | [-49,27] | [-10,-2] | -6 |
| U | +51 | 28 | [5,80] | [23,79] | [36,54] | +44 | [-17,21] | [-16,12] | [-2,4] | +2 |
| N | +52 | 38 | [2,84] | [14,80] | [31,47] | +39 | [-19,23] | [-17,17] | [3,7] | +5 |
| A | +37 | 22 | [4,59] | [15,59] | [28,34] | +28 | [-18,11] | [-16,6] | [-6,-2] | -2 |
| X | +54 | 34 | [0,88] | [20,88] | [39,49] | +43 | [-18,27] | [-17,17] | [3,7] | +5 |


## agreement-flags

**Sensitivity to ties and truncation.** Free counts distinct selected calls that can change grade. Any counts affected requests and Gain counts those initially eligible among them. Can enter counts requests that start outside the gain set and can join it. Each range gives the attainable extremes of a signed count. Both layouts give the same marks, totals and endpoints.

| Panel | Free | Requests / Any | Requests / Gain | Requests / Can enter | Separate extrema over all requests / D<sub>E</sub> | Separate extrema over all requests / D<sub>L</sub> | Separate extrema over all requests / D | Separate extrema over all requests / $D_E-D_L$ | Separate extrema over all requests / P<sub>L</sub> | Separate extrema over all requests / Q<sub>L</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 117 | 104 | 29 | 17 | [70,107] | [7,17] | [78,123] | [54,100] | [-21,-5] | [-8,5] |
| Single | 73 | 62 | 16 | 12 | [44,61] | [12,25] | [58,83] | [19,49] | [-23,-15] | [-5,4] |
| Two cues | 211 | 182 | 43 | 16 | [112,148] | [14,37] | [128,180] | [75,134] | [-42,-22] | [-19,8] |
| U | 97 | 77 | 19 | 15 | [30,51] | [2,16] | [34,66] | [15,49] | [-10,-1] | [-3,10] |
| N | 112 | 87 | 19 | 16 | [27,52] | [7,19] | [35,69] | [8,43] | [-16,-4] | [-4,11] |
| A | 88 | 68 | 9 | 12 | [21,32] | [5,11] | [27,43] | [11,27] | [-12,-10] | [-5,-1] |
| X | 95 | 83 | 15 | 11 | [34,49] | [9,17] | [44,65] | [17,40] | [-10,-3] | [2,10] |


## pool-order

**The same four photo panels give opposite rankings.** Here $K,S$ count correct answers under counts alone (100) and suffix weights alone (001). Net is $S-K$. The 95% empirical radius $r$ concerns one net at a time. Flags gives the range after varying marked grades. Requests counts each request once. Pairs doubles the contributions of Single and U to give each pair eight units. The last two columns give rounded lower bounds on the percentage of resamples with a positive overall and negative gain net, first as recorded and then under every allowed regrading.

| Panel | All / n | All / K | All / S | All / Net | All / r | All / Flags | Gains / G | Gains / K | Gains / S | Gains / Net | Gains / r | Gains / Flags | Both (%) / Seen | Both (%) / Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 735 | 803 | +68 | 30 | [50,81] | 131 | 106 | 98 | -8 | 17 | [-13,3] | 81.15 | 33.21 |
| Single | 628 | 413 | 436 | +23 | 21 | [9,30] | 87 | 71 | 57 | -14 | 11 | [-21,-8] | 97.66 | 67.54 |
| Two cues | 1808 | 1259 | 1342 | +83 | 41 | [51,116] | 226 | 175 | 153 | -22 | 23 | [-37,-8] | 97.03 | 71.74 |
| U | 696 | 449 | 497 | +48 | 22 | [29,63] | 78 | 57 | 53 | -4 | 11 | [-10,5] | 72.34 | 18.30 |
| Requests | 4220 | 2856 | 3078 | +222 | 59 | [139,290] | 522 | 409 | 361 | -48 | 33 | [-81,-8] | 99.85 | 66.55 |
| Pairs | 5544 | 3718 | 4011 | +293 | 79 | [177,383] | 687 | 537 | 471 | -66 | 43 | [-112,-11] | 99.90 | 67.66 |


## pool-losses

**Which answers would a replacement lose?** First split $S-K$ by the grades $b,o$ of the two anchors. For each replacement count newly correct answers, missed gains and other losses. Net is additions less both losses. Flags gives its regrading range.

| Panel | S-K by bo / 00 | S-K by bo / 01 | S-K by bo / 10 | S-K by bo / 11 | Replace O with 100 / Add | Replace O with 100 / Miss | Replace O with 100 / Other | Replace O with 100 / Net | Replace O with 100 / Flags | Replace O with 001 / Add | Replace O with 001 / Miss | Replace O with 001 / Other | Replace O with 001 / Net | Replace O with 001 / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | +59 | -8 | +11 | +6 | 25 | 25 | 16 | -16 | [-32,-2] | 95 | 33 | 10 | +52 | [32,65] |
| Single | +24 | -14 | +12 | +1 | 13 | 16 | 10 | -13 | [-24,0] | 49 | 30 | 9 | +10 | [0,15] |
| Two cues | +95 | -22 | +9 | +1 | 37 | 51 | 22 | -36 | [-60,-1] | 141 | 73 | 21 | +47 | [25,81] |
| U | +33 | -4 | +16 | +3 | 13 | 21 | 8 | -16 | [-30,1] | 62 | 25 | 5 | +32 | [12,51] |
| Requests | +211 | -48 | +48 | +11 | 88 | 113 | 56 | -81 | [-146,-2] | 347 | 161 | 45 | +141 | [69,212] |


## eight-family

**Does balancing just the allocator's prefix help?** On 1,716 Familiar and Single requests, subtract the alternative from 101. The two Alt. columns give its code and score. Count successes on all requests or on ordinary gains, or give triple credit on gains. Flags gives the range after regrading. Percentages count empirical pair resamples with absolute deviation below or at most $r$. Both requires a net above $r$ and a positive lower grade bound.

| Score | Alt. | 101 | Alt. | Net | Flags | r | <r (%) | ≤ r (%) | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 111 | 1274 | 1177 | +97 | [71,119] | 35 | 98.99 | 99.19 | Yes |
| All | 100 | 1274 | 1148 | +126 | [98,150] | 43 | 99.03 | 99.19 | Yes |
| All | 001 | 1274 | 1239 | +35 | [16,62] | 39 | 99.14 | 99.29 | No |
| Gains | 100 | 206 | 177 | +29 | [19,44] | 17 | 98.72 | 99.17 | Yes |
| Gains | 001 | 206 | 155 | +51 | [44,57] | 24 | 99.02 | 99.27 | Yes |
| Triple | 111 | 1686 | 1613 | +73 | [25,99] | 46 | 99.04 | 99.19 | Yes |


## eight-prefix

**Equal minus skewed nominal prefix totals at fixed sites and suffix rule.** $G$ counts gains from 000 to 111. Err. counts preview errors and Marked counts requests with a flag among the selected eight. F and S are Familiar and Single, T is Two cues and U the original prompts without an added field. Each net counts additional correct answers over all $n$ requests.

| Panel | n | G | Err. | Marked | 000-010 / Net | 000-010 / Flags | 001-011 / Net | 001-011 / Flags | 100-110 / Net | 100-110 / Flags | 101-111 / Net | 101-111 / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1088 | 131 | 58 | 126 | +166 | [150,191] | +94 | [74,119] | +143 | [127,156] | +60 | [42,77] |
| Single | 628 | 87 | 42 | 74 | +101 | [91,116] | +42 | [26,50] | +86 | [77,104] | +37 | [29,42] |
| Two cues | 1808 | 226 | 50 | 220 | +337 | [294,376] | +145 | [111,177] | +306 | [262,339] | +117 | [96,146] |
| U | 696 | 78 | 16 | 103 | +105 | [83,119] | +54 | [38,68] | +91 | [75,108] | +49 | [33,70] |
| F + S | 1716 | 218 | 100 | 200 | +267 | [241,307] | +136 | [100,169] | +229 | [204,260] | +97 | [71,119] |
| T + U | 2504 | 304 | 66 | 323 | +442 | [377,495] | +199 | [149,245] | +397 | [337,447] | +166 | [129,216] |
| All | 4220 | 522 | 166 | 523 | +709 | [618,802] | +335 | [249,414] | +626 | [541,707] | +263 | [200,335] |


## eight-choices

**All eight readings on the four photo panels.** All and Kept count successes overall and on gains from 000 to 111. Relative to 111 count new successes, missed gains and other losses. Triple gives two extra units per retained gain. In the last six columns subtract the row from 101 on each score and vary every marked grade, recomputing gains. Count each request once. Subtotals refer to the completed and previously measured grids ([eight-prefix](agreement.md#eight-prefix)).

| Panel | Bits | Successes / All | Successes / Kept | vs. 111 / Add | vs. 111 / Miss | vs. 111 / Other | Triple | All / Net | All / Flags | Gains / Net | Gains / Flags | Triple / Net | Triple / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 000 | 677 | 0 | 57 | 131 | 0 | 677 | +134 | [112,158] | +124 | [115,139] | +382 | [342,436] |
|  | 001 | 803 | 98 | 95 | 33 | 10 | 999 | +8 | [-7,29] | +26 | [20,29] | +60 | [33,87] |
|  | 010 | 511 | 6 | 61 | 125 | 176 | 523 | +300 | [289,322] | +118 | [108,133] | +536 | [505,588] |
|  | 011 | 709 | 47 | 55 | 84 | 13 | 803 | +102 | [84,131] | +77 | [67,92] | +256 | [218,315] |
|  | 100 | 735 | 106 | 25 | 25 | 16 | 947 | +76 | [60,93] | +18 | [13,27] | +112 | [86,147] |
|  | 101 | 811 | 124 | 78 | 7 | 11 | 1059 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 592 | 58 | 31 | 73 | 117 | 708 | +219 | [201,235] | +66 | [54,78] | +351 | [309,391] |
|  | 111 | 751 | 131 | 0 | 0 | 0 | 1013 | +60 | [42,77] | -7 | [-13,-6] | +46 | [16,65] |
| Single | 000 | 374 | 0 | 35 | 87 | 0 | 374 | +89 | [83,100] | +82 | [81,90] | +253 | [245,280] |
|  | 001 | 436 | 57 | 49 | 30 | 9 | 550 | +27 | [23,33] | +25 | [24,28] | +77 | [71,89] |
|  | 010 | 273 | 2 | 38 | 85 | 106 | 277 | +190 | [187,203] | +80 | [76,88] | +350 | [339,379] |
|  | 011 | 394 | 26 | 36 | 61 | 7 | 446 | +69 | [55,77] | +56 | [54,62] | +181 | [163,201] |
|  | 100 | 413 | 71 | 13 | 16 | 10 | 555 | +50 | [38,57] | +11 | [6,17] | +72 | [50,91] |
|  | 101 | 463 | 82 | 50 | 5 | 8 | 627 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 327 | 34 | 22 | 53 | 68 | 395 | +136 | [130,146] | +48 | [43,56] | +232 | [216,258] |
|  | 111 | 426 | 87 | 0 | 0 | 0 | 600 | +37 | [29,42] | -5 | [-10,-4] | +27 | [9,34] |
| Two cues | 000 | 1130 | 0 | 61 | 226 | 0 | 1130 | +282 | [247,315] | +202 | [182,221] | +686 | [611,757] |
|  | 001 | 1342 | 153 | 141 | 73 | 21 | 1648 | +70 | [40,96] | +49 | [38,61] | +168 | [116,218] |
|  | 010 | 793 | 9 | 48 | 217 | 333 | 811 | +619 | [584,648] | +193 | [169,212] | +1005 | [922,1072] |
|  | 011 | 1197 | 91 | 61 | 135 | 24 | 1379 | +215 | [182,242] | +111 | [97,127] | +437 | [376,496] |
|  | 100 | 1259 | 175 | 37 | 51 | 22 | 1609 | +153 | [122,181] | +27 | [11,44] | +207 | [144,269] |
|  | 101 | 1412 | 202 | 153 | 24 | 12 | 1816 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 953 | 79 | 30 | 147 | 225 | 1111 | +459 | [418,486] | +123 | [98,140] | +705 | [614,766] |
|  | 111 | 1295 | 226 | 0 | 0 | 0 | 1747 | +117 | [96,146] | -24 | [-34,-17] | +69 | [28,112] |
| U | 000 | 415 | 0 | 28 | 78 | 0 | 415 | +99 | [85,120] | +69 | [64,79] | +237 | [213,278] |
|  | 001 | 497 | 53 | 62 | 25 | 5 | 603 | +17 | [0,40] | +16 | [11,23] | +49 | [22,86] |
|  | 010 | 310 | 7 | 16 | 71 | 100 | 324 | +204 | [184,223] | +62 | [57,73] | +328 | [298,369] |
|  | 011 | 443 | 29 | 30 | 49 | 3 | 501 | +71 | [59,87] | +40 | [31,49] | +151 | [121,185] |
|  | 100 | 449 | 57 | 13 | 21 | 8 | 563 | +65 | [50,82] | +12 | [4,23] | +89 | [58,128] |
|  | 101 | 514 | 69 | 67 | 9 | 9 | 652 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 358 | 30 | 18 | 48 | 77 | 418 | +156 | [138,177] | +39 | [29,51] | +234 | [196,279] |
|  | 111 | 465 | 78 | 0 | 0 | 0 | 621 | +49 | [33,70] | -9 | [-20,-4] | +31 | [-7,62] |
| F + S | 000 | 1051 | 0 | 92 | 218 | 0 | 1051 | +223 | [195,258] | +206 | [196,229] | +635 | [587,716] |
|  | 001 | 1239 | 155 | 144 | 63 | 19 | 1549 | +35 | [16,62] | +51 | [44,57] | +137 | [104,176] |
|  | 010 | 784 | 8 | 99 | 210 | 282 | 800 | +490 | [476,525] | +198 | [184,221] | +886 | [844,967] |
|  | 011 | 1103 | 73 | 91 | 145 | 20 | 1249 | +171 | [139,208] | +133 | [121,154] | +437 | [381,516] |
|  | 100 | 1148 | 177 | 38 | 41 | 26 | 1502 | +126 | [98,150] | +29 | [19,44] | +184 | [136,238] |
|  | 101 | 1274 | 206 | 128 | 12 | 19 | 1686 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 919 | 92 | 53 | 126 | 185 | 1103 | +355 | [331,381] | +114 | [97,134] | +583 | [525,649] |
|  | 111 | 1177 | 218 | 0 | 0 | 0 | 1613 | +97 | [71,119] | -12 | [-23,-10] | +73 | [25,99] |
| T + U | 000 | 1545 | 0 | 89 | 304 | 0 | 1545 | +381 | [332,435] | +271 | [246,300] | +923 | [824,1035] |
|  | 001 | 1839 | 206 | 203 | 98 | 26 | 2251 | +87 | [40,136] | +65 | [49,84] | +217 | [138,304] |
|  | 010 | 1103 | 16 | 64 | 288 | 433 | 1135 | +823 | [768,871] | +255 | [226,285] | +1333 | [1220,1441] |
|  | 011 | 1640 | 120 | 91 | 184 | 27 | 1880 | +286 | [241,329] | +151 | [128,176] | +588 | [497,681] |
|  | 100 | 1708 | 232 | 50 | 72 | 30 | 2172 | +218 | [172,263] | +39 | [15,67] | +296 | [202,397] |
|  | 101 | 1926 | 271 | 220 | 33 | 21 | 2468 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 1311 | 109 | 48 | 195 | 302 | 1529 | +615 | [556,663] | +162 | [127,191] | +939 | [810,1045] |
|  | 111 | 1760 | 304 | 0 | 0 | 0 | 2368 | +166 | [129,216] | -33 | [-54,-21] | +100 | [21,174] |
| All | 000 | 2596 | 0 | 181 | 522 | 0 | 2596 | +604 | [527,693] | +477 | [442,529] | +1558 | [1411,1751] |
|  | 001 | 3078 | 361 | 347 | 161 | 45 | 3800 | +122 | [56,198] | +116 | [93,141] | +354 | [242,480] |
|  | 010 | 1887 | 24 | 163 | 498 | 715 | 1935 | +1313 | [1244,1396] | +453 | [410,506] | +2219 | [2064,2408] |
|  | 011 | 2743 | 193 | 182 | 329 | 47 | 3129 | +457 | [380,537] | +284 | [249,330] | +1025 | [878,1197] |
|  | 100 | 2856 | 409 | 88 | 113 | 56 | 3674 | +344 | [270,413] | +68 | [34,111] | +480 | [338,635] |
|  | 101 | 3200 | 477 | 348 | 45 | 40 | 4154 | 0 | [0,0] | 0 | [0,0] | 0 | [0,0] |
|  | 110 | 2230 | 201 | 101 | 321 | 487 | 2632 | +970 | [887,1044] | +276 | [224,325] | +1522 | [1335,1694] |
|  | 111 | 2937 | 522 | 0 | 0 | 0 | 3981 | +263 | [200,335] | -45 | [-77,-31] | +173 | [46,273] |


## eight-frontier

**Which reading wins at each value of a retained correction?** Include ties. Gaps in the last column mean that no single reading is always optimal. Each interval refers to the indicated panel mix ([eight-prefix](agreement.md#eight-prefix)).

| Panel | Recorded grades | Under every allowed regrading |
| --- | ---: | ---: |
| Familiar | 101 [1,67/7] 111 [67/7,∞) | 101 [27/20,55/13] 111 [83/6,∞) |
| Single | 101 [1,42/5] 111 [42/5,∞) | 101 [1,39/10] 111 [23/2,∞) |
| Two cues | 101 [1,47/8] 111 [47/8,∞) | 101 [1,65/17] 111 [163/17,∞) |
| U | 101 [1,58/9] 111 [58/9,∞) | 101 [1,53/20] 111 [37/2,∞) |
| F + S | 101 [1,109/12] 111 [109/12,∞) | 101 [1,94/23] 111 [129/10,∞) |
| T + U | 101 [1,199/33] 111 [199/33,∞) | 101 [1,61/18] 111 [79/7,∞) |
| All | 101 [1,308/45] 111 [308/45,∞) | 101 [1,277/77] 111 [366/31,∞) |


## eight-mix

**Change the reference while holding both candidates fixed.** For retained, departing and entering gains, show size $n$ and exclusive M and C successes. QP changes the upper anchor to 101. PQ changes the lower to 010. The last columns count eligible extra grades and those needed to recover the matched net alone.

| Panel | Pair | Retained / n | Retained / M | Retained / C | Departing / n | Departing / M | Departing / C | Entering / n | Entering / M | Entering / C | Extra grades / Eligible | Extra grades / Used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | QP | 124 | 17 | 21 | 7 | 0 | 4 | 59 | 43 | 1 | 411 | 107 |
|  | PQ | 125 | 30 | 41 | 6 | 1 | 1 | 176 | 86 | 7 | 751 | 199 |
| S | QP | 82 | 9 | 21 | 5 | 0 | 2 | 44 | 19 | 0 | 254 | 58 |
|  | PQ | 85 | 14 | 21 | 2 | 0 | 1 | 106 | 51 | 2 | 426 | 105 |
| T | QP | 202 | 24 | 41 | 24 | 3 | 8 | 136 | 83 | 4 | 678 | 193 |
|  | PQ | 217 | 56 | 45 | 9 | 4 | 3 | 333 | 173 | 9 | 1295 | 335 |
| U | QP | 69 | 11 | 14 | 9 | 1 | 2 | 50 | 32 | 0 | 281 | 69 |
|  | PQ | 71 | 18 | 18 | 7 | 0 | 1 | 100 | 54 | 0 | 465 | 113 |
| F + S | QP | 206 | 26 | 42 | 12 | 0 | 6 | 103 | 62 | 1 | 665 | 165 |
|  | PQ | 210 | 44 | 62 | 8 | 1 | 2 | 282 | 137 | 9 | 1177 | 304 |
| T + U | QP | 271 | 35 | 55 | 33 | 4 | 10 | 186 | 115 | 4 | 959 | 262 |
|  | PQ | 288 | 74 | 63 | 16 | 4 | 4 | 433 | 227 | 9 | 1760 | 448 |
| All | QP | 477 | 61 | 97 | 45 | 4 | 16 | 289 | 177 | 5 | 1624 | 427 |
|  | PQ | 498 | 118 | 125 | 24 | 5 | 6 | 715 | 364 | 18 | 2937 | 752 |


## eight-shift

**How far does the comparison move?** M minus C on ordinary gains and on gains with prefix sums matched throughout. Shift subtracts ordinary from matched. Flags gives the marked range. The six radii per panel or pool form one family, separate from [eight-family](agreement.md#eight-family).

| Panel | Pair | Ordinary / Net | Ordinary / Flags | Ordinary / r | Matched / Net | Matched / Flags | Matched / r | Shift / Net | Shift / Flags | Shift / r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | QP | -8 | [-13,3] | 23 | +38 | [28,50] | 29 | +46 | [34,54] | 18 |
|  | PQ | -11 | [-28,2] | 27 | +68 | [52,85] | 43 | +79 | [70,94] | 30 |
| S | QP | -14 | [-21,-8] | 15 | +7 | [1,12] | 19 | +21 | [17,26] | 12 |
|  | PQ | -8 | [-16,-2] | 16 | +42 | [35,51] | 24 | +50 | [48,56] | 19 |
| T | QP | -22 | [-37,-8] | 31 | +62 | [40,77] | 40 | +84 | [66,97] | 28 |
|  | PQ | +12 | [-9,24] | 33 | +175 | [148,202] | 58 | +163 | [146,191] | 42 |
| U | QP | -4 | [-10,5] | 15 | +29 | [21,38] | 22 | +33 | [23,43] | 16 |
|  | PQ | -1 | [-9,8] | 19 | +54 | [43,63] | 30 | +55 | [46,60] | 20 |
| F + S | QP | -22 | [-34,-5] | 27 | +45 | [29,62] | 34 | +67 | [51,80] | 22 |
|  | PQ | -19 | [-44,0] | 32 | +110 | [87,136] | 49 | +129 | [118,150] | 36 |
| T + U | QP | -26 | [-47,-3] | 35 | +91 | [61,115] | 46 | +117 | [89,140] | 33 |
|  | PQ | +11 | [-18,32] | 38 | +229 | [191,265] | 65 | +218 | [192,251] | 47 |
| All | QP | -48 | [-81,-8] | 44 | +136 | [90,177] | 57 | +184 | [140,220] | 39 |
|  | PQ | -8 | [-62,32] | 49 | +339 | [278,401] | 81 | +347 | [310,401] | 59 |
