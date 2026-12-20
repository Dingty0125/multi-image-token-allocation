# Main text, Tables 1–10

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Which corrections survive on O's cache?](#cache-actions)
- [How much improvement do two changes share?](#site-credit-main)
- [Moving the start of weighting.](#photo-match-main)
- [Same answers, different comparisons.](#prefix-pairs-main)
- [Same first weighted query, different overall winner.](#fixed-query)
- [One change at a time on Two cues.](#factor-main)
- [Outside calibration.](#error-main)
- [Move sites at fixed sums.](#matched-s-main)
- [Three ways to fill the 183 receipt gains in Section 4.5.](#completion)
- [How much of the change comes from the same gains?](#changes)

## cache-actions

**Which corrections survive on O's cache?** Gains and losses against O. $J$ shares gains with Hard. Photos count hits, pages give ANLS points. Suffix multipliers list the prediction first. Only Hard rebuilds.

| Rule | Suffix | Photos / Gain | Photos / Loss | Photos / J | Pages / Gain | Pages / Loss | Pages / J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | (1,1) | 0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Mask | (1,0) | 351 | 74 | 322 | 0.444 | 2.021 | 0.340 |
| Boost | (8/7,1) | 27 | 5 | 26 | 0.157 | 0.195 | 0.000 |
| Both (Z) | (8/7,0) | 356 | 76 | 328 | 0.489 | 1.866 | 0.425 |
| Hard | (1,–) | 389 | 79 | 389 | 4.916 | 2.461 | 4.916 |


## site-credit-main

**How much improvement do two changes share?** Hard and Z gain $G$ and $U$ over O and share $J$. Use hits on photos and component-weighted ANLS points on pages. Ratios are rounded percentages. Half compares $J/G$ with $1/2$ by both checks. Open means unresolved. $J/U$ is descriptive (Section B).

| Panel | G | U | J | U/G | J/G | J/U | Half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos 7B | 389 | 356 | 328 | 91.5 | 84.3 | 92.1 | Above |
| Pages 7B | 4.916 | 0.489 | 0.425 | 10.0 | 8.6 | 86.8 | Below |
| Pages Smol | 3.835 | 1.918 | 1.072 | 50.0 | 27.9 | 55.9 | Open |


## photo-match-main

**Moving the start of weighting.** Gain, movement, signed recovery $H$ and $\Delta=H_{\rm Q}-H_{\rm P}$ in points. Earlier uses separate 7B Familiar batches. Earlier, paired photos and pages have separate bands (the paired starts in Section D, [photo-match-primary](starts.md#photo-match-primary), [page-onset-primary](starts.md#page-onset-primary)).

| Panel | G | Move | H<sub>P</sub> | H<sub>Q</sub> | Δ | 95% for Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 12.32 | 8.27 | -5.70 | 4.14 | 9.83 | [6.12,13.55] |
| Familiar | 12.04 | 8.46 | -5.42 | 3.68 | 9.10 | [5.82,12.38] |
| Single | 13.85 | 9.71 | -7.17 | 3.66 | 10.83 | [6.51,15.15] |
| Doc. 7B | 18.22 | 4.49 | -12.98 | -12.78 | 0.20 | [-2.07,2.48] |
| Doc. Smol | 19.33 | 5.35 | -12.41 | -11.51 | 0.89 | [-1.28,3.07] |


## prefix-pairs-main

**Same answers, different comparisons.** M minus C in hits. PP and QQ match starts. PQ and QP match prefix sums. Gains use 111 over 000. QP compares 001 and 100.

| Match, cases | M | C | Familiar | Single |
| --- | ---: | ---: | ---: | ---: |
| Mask, gains | P | P | -59 | -45 |
| Mask, gains | Q | Q | +40 | +23 |
| 7:1, gains | P | Q | -11 | -8 |
| 1:1, gains | Q | P | -8 | -14 |
| 7:1, all | P | Q | +117 | +67 |
| 1:1, all | Q | P | +68 | +23 |


## fixed-query

**Same first weighted query, different overall winner.** M minus C in hits on the 22-row rerun. On applies the log offset in Eq. 1. All masks agree on suffix offsets.

| 7B photos / Visual queries / Delimiters | Cases | P / On / On | V / On / Off | D / Off / On | Q / Off / Off |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar, all | 1,088 | -28 | +71 | +109 | +211 |
| Familiar, gains | 131 | -60 | -8 | +16 | +41 |
| Single, all | 628 | -20 | +29 | +64 | +110 |
| Single, gains | 88 | -44 | -14 | +7 | +24 |


## factor-main

**One change at a time on Two cues.** B and O get 1,130 and 1,295 right, with 226 gains on 128 pairs and 61 losses. Only gives exclusive single successes on gains. Lost gives gains missed upon removal from 111.

| Change | Bits | All / 1,808 | Gains / 226 | Only | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Counts | 100 | 1,259 | 175 | 47 | 135 |
| Prefix | 010 | 793 | 9 | 1 | 24 |
| Suffix | 001 | 1,342 | 153 | 23 | 147 |


## error-main

**Outside calibration.** Fixed counts corrections to B, split by 111 right (Kept, of 391) or wrong (Else, of 822). Lost counts discarded hits of B. Hits equal $1{,}919+\text{Fixed}-\text{Lost}$. Any takes the best of eleven equal-site replies per request.

| Rule | Hits | Kept | Else | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | 1,919 | 0 | 0 | 0 | 0 |
| 111 | 2,186 | 391 | 0 | 391 | 124 |
| 001 | 2,275 | 263 | 187 | 450 | 94 |
| Keep | 2,403 | 295 | 316 | 611 | 127 |
| 101 | 2,389 | 353 | 230 | 583 | 113 |
| Any | 2,623 | 315 | 389 | 704 | 0 |


## matched-s-main

**Move sites at fixed sums.** Rows give 001 and Keep, then 101 and X. Prefix sums are equal. Change subtracts row one. Radii give joint bands for 16 tests ([matched-s-family](allocation.md#matched-s-family)).

| Sites | Suffix 252/36 / Kept | Suffix 252/36 / Else | Suffix 252/36 / Hits | Suffix 288/0 / Kept | Suffix 288/0 / Else | Suffix 288/0 / Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 144/144 | 263 | 187 | 2,275 | 295 | 316 | 2,403 |
| 252/36 | 353 | 230 | 2,389 | 357 | 319 | 2,475 |
| Change | +90 | +43 | +114 | +62 | +3 | +72 |
| Radius | 38 | 36 | 64 | 35 | 22 | 48 |


## completion

**Three ways to fill the 183 receipt gains in Section 4.5.** The extremes are binary completions of six pooled pairwise tables that also preserve the four totals in each receipt pair and every request's B and O grades. The middle row uses the recorded M and C outcomes. The net is the number of M successes minus C successes.

| Case | M only | C only | Both | Neither | Net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minimum | 22 | 77 | 31 | 53 | -55 |
| **Observed** | 47 | 67 | 23 | 46 | -20 |
| Maximum | 57 | 33 | 40 | 53 | +24 |


## changes

**How much of the change comes from the same gains?** At Q the change in $H$ from 12.5% to 50% retention sums the contribution on common gains (Same) and on gains unique to one endpoint (In/out), in points on the full panel. The panels contain 136 photo pairs, 36 test receipt pairs, 173 document components and 186 training receipt pairs. For documents, membership is evaluated at each score threshold and integrated. [credit-turnover](links.md#credit-turnover) also splits the change by question. Brackets give nominal simultaneous 95% limits for the 16 default changes under whole-group resampling.

| Panel | Size | Fixed total (T=N) / Δ H | Fixed total (T=N) / 95% limits | Fixed total (T=N) / Same | Fixed total (T=N) / In/out | Native total (T=K) / Δ H | Native total (T=K) / 95% limits | Native total (T=K) / Same | Native total (T=K) / In/out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos | 3B | 11.40 | [5.24,17.56] | 6.43 | 4.96 | 9.74 | [4.06,15.43] | 6.25 | 3.49 |
|  | 7B | 6.43 | [1.22,11.65] | 2.94 | 3.49 | 6.89 | [1.83,11.96] | 2.11 | 4.78 |
| Test receipts | 3B | 21.18 | [5.25,37.11] | 11.11 | 10.07 | 19.79 | [5.00,34.59] | 10.42 | 9.38 |
|  | 7B | 19.10 | [7.31,30.89] | 3.47 | 15.62 | 21.53 | [7.27,35.79] | 3.82 | 17.71 |
| Documents | 3B | 8.23 | [2.88,13.59] | 0.42 | 7.81 | 8.17 | [2.61,13.72] | 0.23 | 7.93 |
|  | 7B | 9.34 | [4.00,14.69] | 0.58 | 8.76 | 8.11 | [3.00,13.22] | 0.65 | 7.47 |
| Train receipts | 3B | 30.11 | [23.34,36.88] | 12.30 | 17.81 | 25.13 | [19.06,31.21] | 9.07 | 16.06 |
|  | 7B | 19.76 | [14.40,25.12] | 3.29 | 16.47 | 22.45 | [16.62,28.27] | 3.36 | 19.09 |
