# Matched image odds and expected attention changes

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [How much does a weight change move attention and answers?](#dose-levels)
- [All sixteen comparisons on the photo pairs.](#dose-tests)

## dose-levels

**How much does a weight change move attention and answers?** Evaluation photos. Weights list the prediction first. Shift is mean total variation from O times 100. Hard changes the keys. Gain and loss use O. $J$ counts gains shared with Hard. Cover divides $J$ by Hard's gains and Reverse by the row's own gains, in percent. Flags count active ties or caps. Stars give expectations over whole readings.

| Rule | Weights | Shift | Hits | Gain | Loss | J | Cover | Reverse | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | (1,1) | 0 | 2186 | 0 | 0 | 0 | 0 | – | 52 |
| Hard | (1,–) | – | 2496 | 389 | 79 | 389 | 100 | 100 | 62 |
| Mask | (1,0) | 1.862 | 2463 | 351 | 74 | 322 | 82.78 | 91.74 | 44 |
| Boost | (8/7,1) | 0.571 | 2208 | 27 | 5 | 26 | 6.68 | 96.30 | 51 |
| S4 | (1,1/4) | 1.348 | 2372 | 229 | 43 | 213 | 54.76 | 93.01 | 51 |
| U4 | (4,1) | 8.550 | 2346 | 242 | 82 | 211 | 54.24 | 87.19 | 54 |
| S36 | (1,1/36) | 1.803 | 2456 | 340 | 70 | 313 | 80.46 | 92.06 | 41 |
| U36 | (36,1) | 35.382 | 2348 | 340 | 178 | 283 | 72.75 | 83.24 | 51 |
| Mask* | mix | 1.862 | 2463 | 351 | 74 | 322 | 82.78 | 91.74 | 44 |
| Boost* | mix | 1.862 | 2240.89 | 73.52 | 18.62 | 65.59 | 16.86 | 89.22 | 52.42 |


## dose-tests

**All sixteen comparisons on the photo pairs.** Subtract the second rule from the first. All uses every request. E keeps errors corrected by Hard. Half tests $2J-|{\rm E}|$. Plus and Minus sum positive changes and magnitudes of negative changes in expected hits, before rounding. The two intervals resample pairs and vary flagged grades separately. Above and Below require agreement on a strict sign.

| Comparison | Set | Plus | Minus | Net | Band | Regrading | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mask* vs Boost* | All | 293.24 | 71.14 | 222.11 | [157.20,287.01] | [178.92,275.34] | Above |
| Mask* vs Boost* | E | 259.55 | 3.14 | 256.41 | [202.15,310.67] | [235.57,289.93] | Above |
| S4 vs U4 | All | 95 | 69 | 26 | [-20,72] | [-30,75] | Open |
| S4 vs U4 | E | 37 | 35 | 2 | [-25,29] | [-23,35] | Open |
| S36 vs U36 | All | 202 | 94 | 108 | [41,175] | [59,151] | Above |
| S36 vs U36 | E | 63 | 33 | 30 | [-4,64] | [7,55] | Open |
| Mask vs U4 | All | 184 | 67 | 117 | [57,177] | [71,169] | Above |
| Mask vs U4 | E | 125 | 14 | 111 | [68,154] | [93,146] | Above |
| Mask vs U36 | All | 206 | 91 | 115 | [48,182] | [65,160] | Above |
| Mask vs U36 | E | 65 | 26 | 39 | [5,73] | [18,67] | Above |
| Mask* | Half | 322 | 67 | 255 | [188,322] | [211,307] | Above |
| Boost* | Half | 25.71 | 283.53 | -257.82 | [-319.82,-195.82] | [-311.72,-213.10] | Below |
| S4 | Half | 213 | 176 | 37 | [-28,102] | [-22,86] | Open |
| U4 | Half | 211 | 178 | 33 | [-33,99] | [-35,75] | Open |
| S36 | Half | 313 | 76 | 237 | [171,303] | [190,284] | Above |
| U36 | Half | 283 | 106 | 177 | [111,243] | [130,220] | Above |
