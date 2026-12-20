# Corrections and losses on the original photo cache

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [The two actions on O's cache.](#ordinary-levels)
- [Which step recovers the same answers?](#ordinary-tests)

## ordinary-levels

**The two actions on O's cache.** Each line counts requests, preview errors and correct answers. E selects O wrong and Hard right. Evaluation pools the three panels below Familiar. D masks the partner in the suffix. U multiplies the predicted keys' weights by $8/7$. Z applies both. The panel called U identifies photos, independently of the intervention called U.

| Panel | Set | Requests | Errors | B | O | D | U | Z | Hard | 101 | X |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | All | 1088 | 58 | 677 | 751 | 843 | 753 | 842 | 862 | 811 | 846 |
| Familiar | E | 126 | 1 | 26 | 0 | 103 | 8 | 102 | 126 | 71 | 105 |
| Single | All | 628 | 42 | 374 | 426 | 476 | 433 | 478 | 481 | 463 | 481 |
| Single | E | 76 | 0 | 9 | 0 | 59 | 7 | 61 | 76 | 43 | 62 |
| Two cues | All | 1808 | 50 | 1130 | 1295 | 1456 | 1302 | 1457 | 1465 | 1412 | 1454 |
| Two cues | E | 210 | 0 | 24 | 0 | 179 | 10 | 182 | 210 | 136 | 181 |
| U panel | All | 696 | 16 | 415 | 465 | 531 | 473 | 531 | 550 | 514 | 540 |
| U panel | E | 103 | 0 | 18 | 0 | 84 | 9 | 85 | 103 | 64 | 86 |
| Evaluation | All | 3132 | 108 | 1919 | 2186 | 2463 | 2208 | 2466 | 2496 | 2389 | 2475 |
| Evaluation | E | 389 | 0 | 51 | 0 | 322 | 26 | 328 | 389 | 243 | 329 |


## ordinary-tests

**Which step recovers the same answers?** All denotes the evaluation set. E and Half use just the corrections by Hard over O. Half contrasts each reading's hits with its misses. Plus and Minus sum positive and absolute negative contributions. For a difference they count gains and losses. An interaction can contribute twice. Radius $r$ gives the band around the signed count. Regrade varies flagged outcomes with consistent eligibility. Above and Below require both ranges strictly above or below zero. Open indicates an unresolved sign.

| Set | Contrast | Plus | Minus | Net | r | Band | Regrade | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | D-O | 351 | 74 | +277 | 73 | [204,350] | [231,327] | Above |
| All | Z-U | 331 | 73 | +258 | 72 | [186,330] | [215,309] | Above |
| All | U-O | 27 | 5 | +22 | 18 | [4,40] | [-33,70] | Open |
| All | Z-D | 11 | 8 | +3 | 13 | [-10,16] | [-42,45] | Open |
| All | Interaction | 15 | 34 | -19 | 22 | [-41,3] | [-112,78] | Open |
| E | D-O | 322 | 0 | +322 | 62 | [260,384] | [303,357] | Above |
| E | Z-U | 303 | 1 | +302 | 62 | [240,364] | [279,329] | Above |
| E | U-O | 26 | 0 | +26 | 17 | [9,43] | [13,53] | Above |
| E | Z-D | 6 | 0 | +6 | 8 | [-2,14] | [-13,18] | Open |
| E | Interaction | 6 | 26 | -20 | 18 | [-38,-2] | [-66,4] | Open |
| Half | D | 322 | 67 | +255 | 69 | [186,324] | [211,307] | Above |
| Half | U | 26 | 363 | -337 | 71 | [-408,-266] | [-391,-288] | Below |
| Half | Z | 328 | 61 | +267 | 70 | [197,337] | [220,308] | Above |
| Half | 101 | 243 | 146 | +97 | 66 | [31,163] | [48,140] | Above |
| Half | X | 329 | 60 | +269 | 69 | [200,338] | [217,302] | Above |
| E | Z-101 | 92 | 7 | +85 | 35 | [50,120] | [70,103] | Above |
| E | X-Z | 12 | 11 | +1 | 15 | [-14,16] | [-16,12] | Open |
| E | X-101 | 91 | 5 | +86 | 36 | [50,122] | [69,99] | Above |
| E | D-101 | 87 | 8 | +79 | 35 | [44,114] | [65,103] | Above |
| E | D-U | 297 | 1 | +296 | 61 | [235,357] | [275,329] | Above |
