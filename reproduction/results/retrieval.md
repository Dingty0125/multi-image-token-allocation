# Scanning documents and fetching additional features

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Should we fetch after scanning?](#reader-main)
- [Does fetching extra features help at 384 sites?](#reader-effects)
- [Each fixed action after the full scan.](#reader-actions)
- [Which gains remain out of reach?](#reader-coverage)
- [Order, localization and exclusions.](#reader-slices)
- [One extra page per batch.](#reader-shared)
- [Can regrading erase every deficit?](#missed-credit)
- [Which change recovers credit after retrieval?](#retrieved-scores)
- [Uncertainty for the retrospective comparison.](#retrieved-limits)

## reader-main

**Should we fetch after scanning?** Weighted ANLS points on 1,918 and 475 inputs. $x$ copies stored features, $t$ uses one page, $Z$ takes the best grade across 18 reuse options. $L$ is gain the menu misses. Limits cover twelve contrasts (Section G.2).

| Contrast | MP-DocVQA / Est. | MP-DocVQA / 95% limits | MMLongBench-Doc / Est. | MMLongBench-Doc / 95% limits |
| --- | ---: | ---: | ---: | ---: |
| o-b | 6.96 | [3.96,9.97] | 2.83 | [-1.58,7.24] |
| o-m | 7.83 | [5.15,10.51] | 2.57 | [-1.69,6.82] |
| o-x | 9.59 | [7.16,12.03] | 3.84 | [0.28,7.39] |
| o-t | -0.65 | [-2.24,0.95] | -2.30 | [-5.38,0.78] |
| o-Z | -4.18 | [-7.01,-1.36] | -8.22 | [-12.46,-3.97] |
| 2L-G | -0.001 | [-2.05,2.04] | -1.80 | [-5.29,1.69] |
| G | 11.68 |  | 7.23 |  |
| L | 5.84 |  | 2.72 |  |


## reader-effects

**Does fetching extra features help at 384 sites?** Signed study ANLS differences in points. Standard errors use the original groups. The two sets of simultaneous limits each use the maximum over twelve contrasts. A sign indicates a resolved direction and a dot an unresolved one. A circle marks a constant contrast. First and Any allow arbitrary grades for capped responses or ties at the first or any generation step, respectively. They vary the point estimates without resampling.

| Panel | Effect | Est. | SE | Original groups / 95% limits | Original groups / Sign | Broader groups / 95% limits | Broader groups / Sign | Tie or cap bounds / First | Tie or cap bounds / Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | o-b | +6.96 | 1.07 | [3.96,9.97] | + | [4.01,9.92] | + | [4.04,9.07] | [0.90,11.91] |
|  | o-m | +7.83 | 0.95 | [5.15,10.51] | + | [5.11,10.55] | + | [4.88,9.43] | [1.48,12.50] |
|  | o-x | +9.59 | 0.86 | [7.16,12.03] | + | [7.12,12.07] | + | [6.54,11.60] | [2.79,14.43] |
|  | o-t | -0.65 | 0.57 | [-2.24,0.95] | · | [-2.28,0.99] | · | [-3.31,1.42] | [-5.51,3.99] |
|  | o-Z | -4.18 | 1.00 | [-7.01,-1.36] | − | [-7.41,-0.96] | − | [-18.19,-2.94] | [-26.77,-0.89] |
|  | 2L-G | -0.001 | 0.73 | [-2.05,2.04] | · | [-2.22,2.21] | · | [-5.57,1.61] | [-11.38,3.11] |
| Ext. | o-b | +2.83 | 1.56 | [-1.58,7.24] | · | [-1.56,7.22] | · | [-3.91,9.06] | [-9.42,14.87] |
|  | o-m | +2.57 | 1.51 | [-1.69,6.82] | · | [-1.67,6.80] | · | [-5.79,8.30] | [-11.30,14.78] |
|  | o-x | +3.84 | 1.26 | [0.28,7.39] | + | [0.29,7.38] | + | [-4.05,9.39] | [-11.10,15.80] |
|  | o-t | -2.30 | 1.09 | [-5.38,0.78] | · | [-5.43,0.83] | · | [-7.32,4.07] | [-14.14,9.85] |
|  | o-Z | -8.22 | 1.51 | [-12.46,-3.97] | − | [-12.44,-3.99] | − | [-38.52,-2.75] | [-53.83,2.64] |
|  | 2L-G | -1.80 | 1.24 | [-5.29,1.69] | · | [-5.30,1.70] | · | [-9.61,2.86] | [-15.62,7.69] |


## reader-actions

**Each fixed action after the full scan.** The suffix numbers index the assigned share out of 16. KiB gives the extra feature payload per read before sharing. ANLS and exact match use the study treatment of reserved answers. Lit. and Lit. ex. repeat both with literal strings. These four scores use a scale of 100. Mean length (Steps) includes any stop token and uses the panel weights. Flags counts distinct inputs with a cap or any tie, unweighted. V8 and V14 use 144 additional features and Hard16 uses 192.

| Read | Key | KiB | MP / ANLS | MP / Exact | MP / Lit. | MP / Lit. ex. | MP / Steps | MP / Flags | External / ANLS | External / Exact | External / Lit. | External / Lit. ex. | External / Steps | External / Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U0 |  | 0 | 26.96 | 15.60 | 26.96 | 15.60 | 5.66 | 201 | 14.95 | 8.54 | 14.95 | 8.54 | 5.19 | 65 |
| U1 |  | 0 | 44.42 | 30.34 | 44.42 | 30.34 | 5.75 | 153 | 20.21 | 11.12 | 20.21 | 11.12 | 5.35 | 89 |
| U2 |  | 0 | 49.93 | 35.80 | 49.93 | 35.80 | 5.72 | 123 | 23.87 | 13.63 | 23.87 | 13.63 | 5.45 | 66 |
| U4 |  | 0 | 56.36 | 42.15 | 56.36 | 42.15 | 5.73 | 128 | 28.37 | 17.10 | 28.37 | 17.10 | 5.72 | 67 |
| U8 | B | 0 | 59.57 | 45.20 | 59.62 | 45.25 | 5.79 | 114 | 30.50 | 18.89 | 30.50 | 18.89 | 5.67 | 61 |
| U12 |  | 0 | 59.56 | 45.39 | 59.61 | 45.44 | 5.78 | 113 | 31.43 | 19.35 | 31.43 | 19.35 | 5.63 | 56 |
| U14 | M | 0 | 58.71 | 44.36 | 58.76 | 44.42 | 5.85 | 110 | 30.76 | 18.54 | 30.76 | 18.54 | 6.03 | 70 |
| U15 |  | 0 | 57.27 | 43.55 | 57.32 | 43.60 | 5.96 | 122 | 30.86 | 18.88 | 30.86 | 18.88 | 6.01 | 63 |
| U16 |  | 0 | 55.84 | 42.09 | 55.90 | 42.14 | 5.93 | 138 | 29.75 | 18.32 | 29.75 | 18.32 | 5.99 | 68 |
| X0 |  | 0 | 13.65 | 6.18 | 13.65 | 6.18 | 5.72 | 259 | 8.57 | 3.67 | 8.57 | 3.67 | 5.24 | 91 |
| X1 |  | 0 | 26.73 | 16.83 | 26.73 | 16.83 | 5.67 | 198 | 12.01 | 5.98 | 12.01 | 5.98 | 5.42 | 94 |
| X2 |  | 0 | 36.94 | 25.79 | 36.94 | 25.79 | 5.82 | 176 | 13.90 | 7.45 | 13.90 | 7.45 | 5.43 | 83 |
| X4 |  | 0 | 45.95 | 33.85 | 45.95 | 33.85 | 5.77 | 173 | 19.20 | 10.74 | 19.20 | 10.74 | 5.64 | 65 |
| X8 |  | 0 | 54.08 | 40.02 | 54.08 | 40.02 | 5.80 | 150 | 23.47 | 13.84 | 23.47 | 13.84 | 5.64 | 88 |
| X12 |  | 0 | 56.50 | 42.73 | 56.55 | 42.78 | 5.86 | 130 | 29.28 | 18.09 | 29.28 | 18.09 | 5.81 | 71 |
| X14 |  | 0 | 56.94 | 42.89 | 56.99 | 42.94 | 5.83 | 125 | 29.49 | 18.73 | 29.49 | 18.73 | 6.12 | 68 |
| X15 |  | 0 | 56.82 | 42.89 | 56.88 | 42.94 | 5.94 | 122 | 30.16 | 18.94 | 30.16 | 18.94 | 6.02 | 71 |
| X16 |  | 0 | 56.35 | 42.38 | 56.40 | 42.43 | 5.92 | 135 | 30.99 | 19.76 | 30.99 | 19.76 | 6.06 | 76 |
| V8 | C | 576 | 62.34 | 50.04 | 62.37 | 50.08 | 5.85 | 128 | 28.68 | 17.56 | 28.68 | 17.56 | 5.92 | 65 |
| V14 | O | 576 | 66.54 | 54.59 | 66.63 | 54.68 | 5.90 | 104 | 33.33 | 21.41 | 33.33 | 21.41 | 5.66 | 61 |
| Hard16 |  | 768 | 67.18 | 55.10 | 67.27 | 55.19 | 6.00 | 95 | 35.63 | 23.85 | 35.63 | 23.85 | 5.83 | 62 |


## reader-coverage

**Which gains remain out of reach?** Loss averages $(b-o)_+$. Uncovered credit compares O with the best of five U levels ($0,2,8,14,16$) or all nine. The next three columns partition $G$ into U, the additional amount reached with X and the remainder $L$. Rev. averages $(Z-o)_+$. The percentage is $100L/G$ when defined. The last four columns divide $G$ by recovery with M alone, C alone, both or neither at a shared credit threshold. All credit amounts are in points.

| Panel | Grade | O vs B / G | O vs B / Loss | Uncovered / U<sub>5</sub> | Uncovered / U<sub>9</sub> | Parts of G / U | Parts of G / Extra X | Parts of G / L | Menu / Rev. | Menu / % lost | Fixed controls on G / M | Fixed controls on G / C | Fixed controls on G / Both | Fixed controls on G / None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | ANLS | 11.68 | 4.71 | 7.35 | 7.07 | 4.61 | 1.23 | 5.84 | 10.02 | 49.99 | 0.88 | 7.55 | 1.82 | 1.42 |
|  | Exact | 13.47 | 4.08 | 10.07 | 9.87 | 3.60 | 1.27 | 8.60 | 9.00 | 63.86 | 1.05 | 9.35 | 1.31 | 1.76 |
|  | Lit. | 11.72 | 4.71 | 7.39 | 7.11 | 4.61 | 1.23 | 5.88 | 10.02 | 50.16 | 0.88 | 7.59 | 1.82 | 1.42 |
|  | Lit. ex. | 13.51 | 4.08 | 10.11 | 9.91 | 3.60 | 1.27 | 8.64 | 9.00 | 63.96 | 1.05 | 9.39 | 1.31 | 1.76 |
| Ext. | ANLS | 7.23 | 4.41 | 3.71 | 3.12 | 4.11 | 0.41 | 2.72 | 10.93 | 37.54 | 0.49 | 3.71 | 1.31 | 1.73 |
|  | Exact | 5.21 | 2.69 | 3.25 | 2.49 | 2.71 | 0.14 | 2.36 | 6.84 | 45.24 | 0.21 | 2.98 | 0.48 | 1.54 |
|  | Lit. | 7.23 | 4.41 | 3.71 | 3.12 | 4.11 | 0.41 | 2.72 | 10.93 | 37.54 | 0.49 | 3.71 | 1.31 | 1.73 |
|  | Lit. ex. | 5.21 | 2.69 | 3.25 | 2.49 | 2.71 | 0.14 | 2.36 | 6.84 | 45.24 | 0.21 | 2.98 | 0.48 | 1.54 |


## reader-slices

**Order, localization and exclusions.** Study ANLS in points. Mass gives the percentage of original input weight before renormalization. The first two rows per panel separate the winner's position among the selected two. The next five classify supplied page indices after inference, with a dash for an empty subset. The remaining rows apply one filter apiece to the original panel. Combined file exclusions retain list and None-type questions from the remaining files.

| Panel | Subset | Inputs | Mass | B | M | C | X14 | O | Hard | Z | G | L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | Winner earlier | 923 | 48.8 | 61.20 | 60.15 | 64.76 | 58.48 | 67.91 | 69.34 | 70.88 | 10.79 | 5.33 |
|  | Winner later | 995 | 51.2 | 58.02 | 57.33 | 60.03 | 55.48 | 65.22 | 65.12 | 70.57 | 12.53 | 6.32 |
|  | Label on winner | 1234 | 64.7 | 67.96 | 70.21 | 74.95 | 69.37 | 81.91 | 84.30 | 79.05 | 15.98 | 8.23 |
|  | Label on runner-up | 245 | 12.9 | 61.20 | 48.47 | 49.62 | 43.28 | 47.12 | 39.91 | 75.70 | 3.69 | 1.65 |
|  | Label outside pair | 421 | 21.7 | 33.66 | 30.60 | 32.48 | 28.13 | 32.56 | 32.75 | 42.91 | 3.92 | 1.37 |
|  | Invalid index | 0 | — | — | — | — | — | — | — | — | — | — |
|  | Conflicting labels | 18 | 0.6 | 57.38 | 56.31 | 56.68 | 54.38 | 56.03 | 55.08 | 70.44 | 0.72 | 0.00 |
|  | No repeated pages | 1856 | 97.9 | 59.76 | 58.99 | 62.58 | 57.48 | 66.88 | 67.50 | 70.94 | 11.65 | 5.80 |
| Ext. | Winner earlier | 228 | 47.4 | 31.69 | 31.81 | 27.70 | 30.79 | 33.53 | 37.22 | 41.35 | 5.46 | 2.08 |
|  | Winner later | 247 | 52.6 | 29.43 | 29.81 | 29.57 | 28.31 | 33.14 | 34.19 | 41.72 | 8.83 | 3.29 |
|  | Label on winner | 250 | 54.0 | 40.84 | 42.41 | 37.45 | 40.11 | 45.44 | 50.01 | 52.38 | 8.28 | 3.63 |
|  | Label on runner-up | 60 | 13.0 | 21.58 | 18.21 | 16.91 | 15.34 | 18.55 | 16.57 | 37.81 | 5.29 | 1.37 |
|  | Label outside pair | 160 | 31.6 | 16.55 | 16.09 | 19.16 | 17.18 | 18.89 | 19.18 | 25.09 | 6.57 | 1.83 |
|  | Invalid index | 5 | 1.4 | 30.00 | 30.00 | 15.00 | 30.00 | 30.00 | 30.00 | 30.00 | 0.00 | 0.00 |
|  | Conflicting labels | 0 | — | — | — | — | — | — | — | — | — | — |
|  | No None type | 468 | 98.6 | 30.94 | 31.21 | 29.10 | 29.92 | 33.81 | 36.15 | 42.15 | 7.34 | 2.76 |
|  | Scalar only | 393 | 82.6 | 33.50 | 33.36 | 31.87 | 32.77 | 36.80 | 39.25 | 45.83 | 8.19 | 2.95 |
|  | Valid index | 470 | 98.6 | 30.51 | 30.77 | 28.87 | 29.48 | 33.37 | 35.71 | 41.71 | 7.34 | 2.75 |
|  | All indices valid in file | 462 | 96.7 | 30.86 | 31.26 | 29.02 | 29.71 | 33.61 | 35.91 | 42.17 | 7.31 | 2.64 |
|  | No file mismatch | 470 | 99.2 | 30.75 | 31.02 | 28.92 | 29.73 | 33.60 | 35.92 | 41.89 | 7.29 | 2.74 |
|  | No reported issue | 403 | 83.5 | 29.93 | 30.27 | 27.70 | 28.72 | 32.64 | 34.47 | 41.89 | 7.09 | 2.52 |
|  | No anomaly | 456 | 95.9 | 30.63 | 31.03 | 28.78 | 29.49 | 33.49 | 35.94 | 42.04 | 7.38 | 2.66 |
|  | Combined file exclusions | 384 | 79.3 | 30.06 | 30.57 | 27.77 | 28.68 | 32.80 | 34.79 | 42.51 | 7.25 | 2.45 |


## reader-shared

**One extra page per batch.** There are $D$ displays and $J$ distinct winners counted within displays. Multi counts displays with several winners. Hits counts unweighted inputs whose winner gets the extra vectors. The losses concern coverage of O's gains in points. The last three columns give ordinary study ANLS in points. One uses O on hits and X14 elsewhere.

| Panel | Batch counts / D | Batch counts / J | Batch counts / Multi | Batch counts / Hits | Uncovered gains / $R_*$ | Uncovered gains / R<sub>P</sub> | Uncovered gains / R<sub>X</sub> | Study ANLS / X14 | Study ANLS / One | Study ANLS / O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | 398 | 872 | 267 | 1256 | 0.18 | 0.91 | 1.44 | 56.94 | 64.51 | 66.54 |
| Ext. | 121 | 414 | 120 | 173 | 0.01 | 1.91 | 3.26 | 29.49 | 30.62 | 33.33 |


## missed-credit

**Can regrading erase every deficit?** Strict counts inputs where O beats all 18 reuse actions under every allowed regrading. Full requires one against 18 zeros. Endpoints for $G$, mean lead $\langle Z-o\rangle$, $L$ and covered gain are in points. Fixed uses recorded credits. First and Any free capped calls and ties at the first or any step. Each row uses its panel's full 1,918 MP or 475 external inputs.

| Panel | Grade | Rule | Guaranteed / Strict | Guaranteed / Full | Minimum (points) / G | Minimum (points) / Lead | Minimum (points) / L | Covered / G-L | 100L/G / Low | 100L/G / High |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | ANLS | Fixed | 234 | 65 | 11.68 | 4.18 | 5.84 | [5.84,5.84] | 49.99 | 49.99 |
|  |  | First | 142 | 43 | 10.50 | 2.94 | 3.62 | [5.07,9.23] | 28.32 | 56.84 |
|  |  | Any | 72 | 27 | 9.76 | 0.89 | 1.97 | [4.68,13.42] | 12.89 | 62.46 |
|  | Exact | Fixed | 175 | 175 | 13.47 | 0.39 | 8.60 | [4.87,4.87] | 63.86 | 63.86 |
|  |  | First | 112 | 112 | 12.58 | -1.24 | 5.65 | [4.43,8.80] | 39.10 | 68.68 |
|  |  | Any | 63 | 63 | 11.71 | -3.53 | 3.21 | [3.97,13.61] | 19.06 | 74.37 |
|  | Lit. | Fixed | 235 | 66 | 11.72 | 4.14 | 5.88 | [5.84,5.84] | 50.16 | 50.16 |
|  |  | First | 143 | 44 | 10.54 | 2.90 | 3.66 | [5.07,9.23] | 28.53 | 56.98 |
|  |  | Any | 73 | 28 | 9.80 | 0.85 | 2.01 | [4.68,13.42] | 13.11 | 62.58 |
|  | Lit. ex. | Fixed | 176 | 176 | 13.51 | 0.35 | 8.64 | [4.87,4.87] | 63.96 | 63.96 |
|  |  | First | 113 | 113 | 12.62 | -1.28 | 5.69 | [4.43,8.80] | 39.26 | 68.76 |
|  |  | Any | 64 | 64 | 11.75 | -3.57 | 3.24 | [3.97,13.61] | 19.25 | 74.43 |
| Ext. | ANLS | Fixed | 27 | 4 | 7.23 | 8.22 | 2.72 | [4.52,4.52] | 37.54 | 37.54 |
|  |  | First | 12 | 2 | 6.45 | 2.75 | 1.23 | [3.48,10.84] | 10.22 | 64.56 |
|  |  | Any | 5 | 2 | 6.12 | -2.64 | 0.87 | [3.18,16.49] | 5.02 | 77.33 |
|  | Exact | Fixed | 12 | 12 | 5.21 | 4.48 | 2.36 | [2.85,2.85] | 45.24 | 45.24 |
|  |  | First | 6 | 6 | 4.72 | -1.65 | 1.20 | [1.82,9.06] | 11.68 | 79.96 |
|  |  | Any | 3 | 3 | 4.59 | -8.24 | 0.72 | [1.82,15.83] | 4.33 | 88.18 |
|  | Lit. | Fixed | 27 | 4 | 7.23 | 8.22 | 2.72 | [4.52,4.52] | 37.54 | 37.54 |
|  |  | First | 12 | 2 | 6.45 | 2.75 | 1.23 | [3.48,10.84] | 10.22 | 64.56 |
|  |  | Any | 5 | 2 | 6.12 | -2.64 | 0.87 | [3.18,16.49] | 5.02 | 77.33 |
|  | Lit. ex. | Fixed | 12 | 12 | 5.21 | 4.48 | 2.36 | [2.85,2.85] | 45.24 | 45.24 |
|  |  | First | 6 | 6 | 4.72 | -1.65 | 1.20 | [1.82,9.06] | 11.68 | 79.96 |
|  |  | Any | 3 | 3 | 4.59 | -8.24 | 0.72 | [1.82,15.83] | 4.33 | 88.18 |


## retrieved-scores

**Which change recovers credit after retrieval?** All scores are weighted points. The four cells following $G$ give M alone, C alone, both and neither on the gain thresholds. M minus C uses the whole denominator for the mean difference (All), the contribution on gains ($H$) and its complement (Other). Below each panel's four scoring rules, each filter uses study ANLS with the same definitions as in [reader-slices](retrieval.md#reader-slices). Valid file requires all supplied indices to be valid. Combined applies the joint file exclusions.

| Panel | Rule | Inputs | Mean credit / B | Mean credit / M | Mean credit / C | Mean credit / O | On gains / G | On gains / M only | On gains / C only | On gains / Both | On gains / None | M minus C / All | M minus C / Gains | M minus C / Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | ANLS | 1918 | 59.57 | 58.71 | 62.34 | 66.54 | 11.68 | 0.88 | 7.55 | 1.82 | 1.42 | -3.63 | -6.67 | +3.04 |
|  | Exact | 1918 | 45.20 | 44.36 | 50.04 | 54.59 | 13.47 | 1.05 | 9.35 | 1.31 | 1.76 | -5.68 | -8.30 | +2.62 |
|  | Lit. | 1918 | 59.62 | 58.76 | 62.37 | 66.63 | 11.72 | 0.88 | 7.59 | 1.82 | 1.42 | -3.62 | -6.71 | +3.09 |
|  | Lit. ex. | 1918 | 45.25 | 44.42 | 50.08 | 54.68 | 13.51 | 1.05 | 9.39 | 1.31 | 1.76 | -5.66 | -8.34 | +2.68 |
|  | No repeat | 1856 | 59.76 | 58.99 | 62.58 | 66.88 | 11.65 | 0.88 | 7.56 | 1.80 | 1.42 | -3.59 | -6.68 | +3.09 |
| Ext. | ANLS | 475 | 30.50 | 30.76 | 28.68 | 33.33 | 7.23 | 0.49 | 3.71 | 1.31 | 1.73 | +2.08 | -3.22 | +5.30 |
|  | Exact | 475 | 18.89 | 18.54 | 17.56 | 21.41 | 5.21 | 0.21 | 2.98 | 0.48 | 1.54 | +0.97 | -2.77 | +3.74 |
|  | Lit. | 475 | 30.50 | 30.76 | 28.68 | 33.33 | 7.23 | 0.49 | 3.71 | 1.31 | 1.73 | +2.08 | -3.22 | +5.30 |
|  | Lit. ex. | 475 | 18.89 | 18.54 | 17.56 | 21.41 | 5.21 | 0.21 | 2.98 | 0.48 | 1.54 | +0.97 | -2.77 | +3.74 |
|  | No None type | 468 | 30.94 | 31.21 | 29.10 | 33.81 | 7.34 | 0.50 | 3.76 | 1.32 | 1.76 | +2.11 | -3.27 | +5.38 |
|  | Scalar only | 393 | 33.50 | 33.36 | 31.87 | 36.80 | 8.19 | 0.36 | 4.26 | 1.58 | 1.98 | +1.48 | -3.90 | +5.38 |
|  | Valid index | 470 | 30.51 | 30.77 | 28.87 | 33.37 | 7.34 | 0.50 | 3.76 | 1.32 | 1.75 | +1.90 | -3.27 | +5.16 |
|  | Valid file | 462 | 30.86 | 31.26 | 29.02 | 33.61 | 7.31 | 0.51 | 3.67 | 1.35 | 1.79 | +2.23 | -3.16 | +5.40 |
|  | No mismatch | 470 | 30.75 | 31.02 | 28.92 | 33.60 | 7.29 | 0.49 | 3.74 | 1.32 | 1.75 | +2.10 | -3.25 | +5.34 |
|  | No issue | 403 | 29.93 | 30.27 | 27.70 | 32.64 | 7.09 | 0.59 | 3.89 | 1.29 | 1.33 | +2.57 | -3.30 | +5.87 |
|  | No anomaly | 456 | 30.63 | 31.03 | 28.78 | 33.49 | 7.38 | 0.51 | 3.70 | 1.36 | 1.81 | +2.25 | -3.19 | +5.44 |
|  | Combined | 384 | 30.06 | 30.57 | 27.77 | 32.80 | 7.25 | 0.62 | 3.88 | 1.35 | 1.40 | +2.80 | -3.27 | +6.07 |


## retrieved-limits

**Uncertainty for the retrospective comparison.** The two sets of nominal limits each use a maximum over four M minus C contrasts. First and Any instead give attainable differences at fixed inputs when grades can change on capped calls and those with first-step or any-step ties.

| Panel | Measure | Est. | Nominal 95% limits / Original | Nominal 95% limits / Wider | Free grades / First | Free grades / Any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MP | All | -3.63 | [-6.34,-0.92] | [-6.41,-0.85] | [-5.71,-0.77] | [-9.05,2.66] |
|  | Gains | -6.67 | [-8.44,-4.91] | [-8.52,-4.82] | [-7.10,-5.28] | [-8.05,-3.78] |
| Ext. | All | +2.08 | [-2.26,6.42] | [-2.27,6.43] | [-5.21,10.21] | [-11.31,15.23] |
|  | Gains | -3.22 | [-5.33,-1.11] | [-5.32,-1.12] | [-5.34,0.14] | [-7.63,2.39] |
