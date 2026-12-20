# Shared credit, identification, grading and weight sweeps on pages

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Which of Hard's gains does the fixed rule Z recover?](#site-credit-levels)
- [Net change, step sizes and shared improvements.](#site-credit-family)
- [Does the choice of grading scale change the majority?](#credit-scale-grid)
- [Does the preview agree with the annotation?](#preview-mix-parts)
- [Vary the disagreement mass q from zero to the page rate D (15.296%).](#preview-mix-limits)
- [Whose corrections should survive?](#protected-cells)
- [A retrospective family of three.](#protected-tests)
- [How many corrections does a replacement forfeit?](#price-lines)
- [Same prices, different decisions.](#price-decisions)
- [How much can eleven settings recover on O's page keys?](#quota-levels)
- [Does a fixed choice recover more than half?](#quota-tests)
- [Other ways to count the same page answers.](#quota-other)

## site-credit-levels

**Which of Hard's gains does the fixed rule Z recover?** Photos count hits. Pages use component-weighted ANLS points. Err. counts incorrect previews and Flag counts records with a tie or cap on O, Z or Hard. Of Hard's improvements $G$ over O, Z also supplies $J$. Extra credits Z beyond both. Losses $L_h,L_z$ are measured against O and $W$ is credit Hard has over Z. Net and Gross give the two observed percentages defined below. A dash indicates a nonpositive denominator.

| Panel | n | Err. | Flag | O | Z | Hard | G | J | Extra | L<sub>h</sub> | L<sub>z</sub> | W | Net % | Gross % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos | 3132 | 108 | 140 | 2186 | 2466 | 2496 | 389 | 328 | 28 | 79 | 76 | 92 | 90.3 | 84.3 |
| Pages 7B | 834 | 126 | 84 | 75.39 | 74.01 | 77.85 | 4.92 | 0.42 | 0.06 | 2.46 | 1.87 | 4.87 | -56.1 | 8.6 |
| Pages Smol | 834 | 126 | 146 | 45.23 | 44.93 | 45.88 | 3.84 | 1.07 | 0.85 | 3.19 | 2.22 | 3.37 | -46.1 | 27.9 |


## site-credit-family

**Net change, step sizes and shared improvements.** Use the same units as in [site-credit-levels](overlap.md#site-credit-levels). Sign needs strict agreement between the empirical band and flag limits. Below and Through give percentages within absolute deviation less than and at most $r$, respectively. Compute directions before rounding.

| Panel | Test | Value | r | Band | Regrade | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos | D | +310 | 72 | [238,382] | [251,365] | 99.44 | 99.50 | + |
| Photos | N | +250 | 87 | [163,337] | [153,353] | 99.42 | 99.47 | + |
| Photos | C | +267 | 64 | [203,331] | [220,308] | 99.41 | 99.49 | + |
| Pages 7B | D | +2.46 | 3.22 | [-0.77,5.68] | [-1.41,6.94] | 99.44 | 99.45 | open |
| Pages 7B | N | -5.21 | 3.01 | [-8.22,-2.20] | [-13.80,4.71] | 99.44 | 99.45 | open |
| Pages 7B | C | -4.07 | 2.46 | [-6.53,-1.61] | [-7.12,-0.74] | 99.44 | 99.45 | − |
| Pages Smol | D | +0.65 | 2.41 | [-1.76,3.06] | [-8.48,7.95] | 99.44 | 99.45 | open |
| Pages Smol | N | -1.25 | 3.11 | [-4.36,1.86] | [-16.40,13.54] | 99.44 | 99.45 | open |
| Pages Smol | C | -1.69 | 1.68 | [-3.38,-0.01] | [-6.95,2.27] | 99.44 | 99.45 | open |


## credit-scale-grid

**Does the choice of grading scale change the majority?** Use all original two-page questions ($n=834$) or drop both references to every repeated input ($828$). Group gives each component one vote, Record each question one vote. $G$ measures gross improvement from O to Hard, $J$ the part Z retains and $C=2J-G$. Exact match uses counts on Record rows and points on Group rows. All other scores give $C$ in points out of 100. Min and Max span every common nondecreasing change of scale with endpoints fixed. Each $t$ is a cut on the original grades that attains the adjacent extreme. The final block also allows every tied or capped grade to change.

| Reader | n | Unit | Cuts | Exact match / G | Exact match / J | Exact match / C | ANLS / C | Recorded grades / Min | Recorded grades / t | Recorded grades / Max | Recorded grades / t | Allow flags to change / Min | Allow flags to change / t | Allow flags to change / Max | Allow flags to change / t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 834 | Group | 81 | 6.84 | 1.03 | -4.78 | -4.07 | -5.321 | 27/37 | -3.376 | 1/2 | -9.113 | 7/8 | -0.156 | 1/2 |
| 7B | 834 | Record | 81 | 48 | 6 | -36 | -3.72 | -4.796 | 12/17 | -3.118 | 1/2 | -8.633 | 7/8 | 0.360 | 1/2 |
| 7B | 828 | Group | 81 | 6.88 | 1.04 | -4.80 | -4.10 | -5.355 | 27/37 | -3.410 | 1/2 | -9.161 | 7/8 | -0.165 | 1/2 |
| 7B | 828 | Record | 81 | 48 | 6 | -36 | -3.75 | -4.831 | 12/17 | -3.140 | 1/2 | -8.696 | 7/8 | 0.362 | 1/2 |
| Smol | 834 | Group | 116 | 0.37 | 0.12 | -0.14 | -1.69 | -3.493 | 11/20 | -0.141 | 32/33 | -8.751 | 11/20 | 3.054 | 1/2 |
| Smol | 834 | Record | 116 | 3 | 1 | -1 | -1.77 | -3.237 | 11/20 | -0.120 | 32/33 | -9.113 | 2/3 | 3.357 | 1/2 |
| Smol | 828 | Group | 116 | 0.37 | 0.12 | -0.14 | -1.70 | -3.512 | 11/20 | -0.141 | 32/33 | -8.794 | 11/20 | 3.064 | 1/2 |
| Smol | 828 | Record | 116 | 3 | 1 | -1 | -1.78 | -3.261 | 11/20 | -0.121 | 32/33 | -9.179 | 2/3 | 3.382 | 1/2 |


## preview-mix-parts

**Does the preview agree with the annotation?** Count records ($n$) and those with a tie or cap on O, Z or Hard (Flag). Mass gives each stratum's original weight. Here $G$, $J$ and $C=2J-G$ use points out of 100 even for photos. Kept gives $100J/G$ where defined. Low and High allow marked grades to change.

| Panel | Choice | n | Flag | Mass (%) | G | J | Kept (%) | C | Low | High |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos 7B | Match | 3,024 | 137 | 96.552 | 12.864 | 10.847 | 84.32 | 8.829 | 7.341 | 10.185 |
| Photos 7B | Miss | 108 | 3 | 3.448 | 0.000 | 0.000 | – | 0.000 | -1.852 | 0.000 |
| Pages 7B | Match | 708 | 62 | 84.704 | 5.274 | 0.388 | 7.35 | -4.498 | -7.408 | -1.269 |
| Pages 7B | Miss | 126 | 22 | 15.296 | 2.937 | 0.630 | 21.44 | -1.677 | -5.514 | 2.170 |
| Pages Smol | Match | 708 | 118 | 84.704 | 4.426 | 1.202 | 27.16 | -2.022 | -6.341 | 1.871 |
| Pages Smol | Miss | 126 | 28 | 15.296 | 0.563 | 0.351 | 62.32 | 0.139 | -10.289 | 4.469 |


## preview-mix-limits

**Vary the disagreement mass $q$ from zero to the page rate D ($15.296%$).** Keep grades, free marked grades, transform the scale or do both. For each extreme of $C$ report a realizing rate, cut if applicable, and $G,J$ in the units of [preview-mix-parts](overlap.md#preview-mix-parts). Choices can differ between endpoints.

| Panel | Freedom | Lowest contrast / C | Lowest contrast / q | Lowest contrast / Cut | Lowest contrast / G | Lowest contrast / J | Highest contrast / C | Highest contrast / q | Highest contrast / Cut | Highest contrast / G | Highest contrast / J |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photos 7B | Original | 7.479 | D | – | 10.896 | 9.187 | 8.829 | 0 | – | 12.864 | 10.847 |
| Photos 7B | Flags | 5.935 | D | – | 11.319 | 8.627 | 10.185 | 0 | – | 13.426 | 11.806 |
| Photos 7B | Scale | 7.479 | D | 1 | 10.896 | 9.187 | 8.829 | 0 | 1 | 12.864 | 10.847 |
| Photos 7B | Both | 5.935 | D | 1 | 11.319 | 8.627 | 10.185 | 0 | 1 | 13.426 | 11.806 |
| Pages 7B | Original | -4.498 | 0 | – | 5.274 | 0.388 | -4.067 | D | – | 4.916 | 0.425 |
| Pages 7B | Flags | -7.408 | 0 | – | 7.918 | 0.255 | -0.743 | D | – | 7.106 | 3.182 |
| Pages 7B | Scale | -5.865 | 0 | 27/37 | 6.130 | 0.133 | -3.376 | D | 1/2 | 4.248 | 0.436 |
| Pages 7B | Both | -9.481 | 0 | 7/8 | 9.708 | 0.114 | -0.156 | D | 1/2 | 6.429 | 3.137 |
| Pages Smol | Original | -2.022 | 0 | – | 4.426 | 1.202 | -1.691 | D | – | 3.835 | 1.072 |
| Pages Smol | Flags | -6.945 | D | – | 8.368 | 0.711 | 2.268 | D | – | 7.461 | 4.865 |
| Pages Smol | Scale | -4.089 | 0 | 11/20 | 6.163 | 1.037 | 0.061 | 0 | 32/33 | 0.212 | 0.136 |
| Pages Smol | Both | -8.751 | D | 11/20 | 9.651 | 0.450 | 3.054 | D | 1/2 | 8.618 | 5.836 |


## protected-cells

**Whose corrections should survive?** Split the 1,213 errors of B in the Hard photo run by which reference fixes them. Keep and 101 are the same two candidates throughout. Both references allocate 252 sites to the prediction and 36 to the partner. Both totals include the first row.

| O | X | Requests | Keep right | 101 right | Keep minus 101 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Right | Right | 357 | 287 | 345 | -58 |
| Right | Wrong | 34 | 8 | 8 | 0 |
| Wrong | Right | 319 | 291 | 223 | +68 |
| Wrong | Wrong | 503 | 25 | 7 | +18 |
| Right | Either | 391 | 295 | 353 | -58 |
| Either | Right | 676 | 578 | 568 | +10 |


## protected-tests

**A retrospective family of three.** Differences in retained corrections among 3,132 evaluation requests on 557 pairs. Bands use the recorded grades and whole pairs. Regrade varies all flagged grades separately from resampling, including those defining a gain. Change subtracts the first row from the second, paired on every request.

| Reference | Keep minus 101 | Radius | Band | Regrade | Both checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| O | -58 | 29 | [-87,-29] | [-76,-42] | Negative |
| X | +10 | 42 | [-32,52] | [-15,34] | Open |
| Change | +68 | 29 | [39,97] | [44,95] | Positive |


## price-lines

**How many corrections does a replacement forfeit?** One vote per question on the same 3,132 photo requests as in [protected-cells](overlap.md#protected-cells). For each incumbent $R$, protect its corrections over B. Kept counts these corrections retained by the row policy. $D$ gives the row's total hits minus the incumbent's. $L$ counts missed corrections.

| Policy | Hits | Protect O / Kept | Protect O / D | Protect O / L | Protect X / Kept | Protect X / D | Protect X / L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 1,919 | 0 | -267 | 391 | 0 | -556 | 676 |
| 001 | 2,275 | 263 | +89 | 128 | 421 | -200 | 255 |
| Keep | 2,403 | 295 | +217 | 96 | 578 | -72 | 98 |
| Hard | 2,496 | 361 | +310 | 30 | 627 | +21 | 49 |
| 101 | 2,389 | 353 | +203 | 38 | 568 | -86 | 108 |
| X | 2,475 | 357 | +289 | 34 | 676 | 0 | 0 |
| O | 2,186 | 391 | 0 | 0 | 357 | -289 | 319 |
| Z | 2,466 | 362 | +280 | 29 | 643 | -9 | 33 |


## price-decisions

**Same prices, different decisions.** Give a protected success weight $w$ and any other success weight one. Each row takes the smallest advantage on $4\le w\le5$. Regrade allows all active ties and caps to change. The last column gives the separate fraction of whole-pair resamples with a nonpositive advantage under the recorded grades, rounded to three significant figures.

| Protect | Difference | w | Advantage | Regrade | Nonpositive fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| O | Hard minus O | 5 | 190 | [39,277] | $1.66×10^{-6}$ |
| X | X minus B | 4 | 2,584 | [2410,2751] | $9.78×10^{-175}$ |
| X | X minus 001 | 4 | 965 | [831,1083] | $1.73×10^{-59}$ |
| X | X minus Keep | 4 | 366 | [269,483] | $1.51×10^{-19}$ |
| X | X minus Hard | 4 | 126 | [13,251] | $1.47×10^{-5}$ |
| X | X minus 101 | 4 | 410 | [318,524] | $8.31×10^{-30}$ |
| X | X minus O | 4 | 1,246 | [1118,1373] | $1.70×10^{-87}$ |
| X | X minus Z | 4 | 108 | [32,206] | $1.90×10^{-7}$ |


## quota-levels

**How much can eleven settings recover on O's page keys?** Score in component-weighted ANLS points. Gain and loss are gross changes from O. $J$ counts credit shared with Hard's gains, Share gives $100J/G$ and Groups counts components with $J>0$. Ties count any active top tie, First the subset at step one. Marked takes the union of ties and caps. Involved adds the O and Hard flags, using all calls for Any. Counts use the 834 reference records.

| s | Score | Gain | Loss | J | Share | Groups | Ties | First | Caps | Marked | Involved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 13.323 | 1.264 | 63.333 | 0.042 | 0.86 | 3 | 94 | 35 | 5 | 97 | 154 |
| 12 | 27.126 | 1.645 | 49.910 | 0.049 | 0.99 | 4 | 72 | 29 | 1 | 73 | 129 |
| 24 | 41.157 | 2.036 | 36.271 | 0.467 | 9.50 | 8 | 56 | 24 | 2 | 58 | 115 |
| 48 | 54.543 | 2.396 | 23.244 | 0.189 | 3.84 | 7 | 60 | 26 | 2 | 61 | 120 |
| 96 | 65.871 | 1.710 | 11.231 | 0.173 | 3.51 | 5 | 46 | 20 | 1 | 46 | 100 |
| 192 | 71.213 | 1.370 | 5.547 | 0.219 | 4.46 | 6 | 39 | 20 | 1 | 39 | 95 |
| 288 | 74.011 | 0.607 | 1.988 | 0.100 | 2.03 | 4 | 44 | 19 | 4 | 46 | 92 |
| 336 | 75.391 | 0.000 | 0.000 | 0.000 | 0.00 | 0 | 36 | 21 | 2 | 38 | 63 |
| 360 | 75.018 | 0.185 | 0.558 | 0.185 | 3.75 | 4 | 40 | 17 | 3 | 41 | 79 |
| 372 | 75.086 | 0.445 | 0.750 | 0.433 | 8.80 | 7 | 45 | 20 | 2 | 47 | 85 |
| 384 | 74.015 | 0.489 | 1.866 | 0.425 | 8.64 | 10 | 43 | 21 | 1 | 43 | 84 |
| Any | 79.612 | 4.220 | 0.000 | 1.263 | 25.68 | 25 | – | – | – | – | 334 |


## quota-tests

**Does a fixed choice recover more than half?** $C$ is twice the shared gain minus Hard's gross gain in points. Active counts components with nonzero signed sum. Radius $r$ gives the symmetric band. Below and Through count absolute deviations less than and at most $r$. Above and Below in the final column require agreement with the separate regrading interval. Open means unresolved.

| s | C | Active | r | Band | Regrade | Below | Through | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | -4.832 | 51 | 2.600 | [-7.432,-2.232] | [-8.463,-1.051] | 119500 | 119501 | Below |
| 12 | -4.819 | 51 | 2.604 | [-7.423,-2.215] | [-7.869,-2.343] | 119500 | 119501 | Below |
| 24 | -3.982 | 51 | 2.645 | [-6.626,-1.337] | [-6.693,-1.455] | 119500 | 119501 | Below |
| 48 | -4.539 | 51 | 2.615 | [-7.154,-1.924] | [-7.389,-1.261] | 119500 | 119501 | Below |
| 96 | -4.571 | 51 | 2.628 | [-7.199,-1.942] | [-6.758,-1.962] | 119500 | 119501 | Below |
| 192 | -4.478 | 51 | 2.606 | [-7.084,-1.872] | [-6.148,-1.388] | 119500 | 119501 | Below |
| 288 | -4.716 | 51 | 2.626 | [-7.343,-2.090] | [-6.796,-1.435] | 119500 | 119501 | Below |
| 336 | -4.916 | 51 | 2.603 | [-7.520,-2.313] | [-8.664,-4.448] | 119500 | 119501 | Below |
| 360 | -4.547 | 49 | 2.567 | [-7.114,-1.980] | [-7.297,-1.486] | 119500 | 119501 | Below |
| 372 | -4.051 | 50 | 2.624 | [-6.675,-1.427] | [-7.503,-0.931] | 119500 | 119501 | Below |
| 384 | -4.067 | 49 | 2.567 | [-6.634,-1.500] | [-7.118,-0.743] | 119500 | 119501 | Below |
| Any | -2.391 | 49 | 2.633 | [-5.024,0.242] | [-4.365,5.912] | 119500 | 119501 | Open |


## quota-other

**Other ways to count the same page answers.** Exact uses hits on all 834 records with equal votes. Agreement retains 708 records where prediction matches annotation and rescales their original component weights to sum to one. Unique omits all six references to the three repeated inputs and recalculates component weights on the remaining 828 records. The latter two use ANLS points. Gain and Loss compare to O. Share gives $100J/G$ with a separate denominator in each block. All are descriptive.

| s | Exact / Gain | Exact / Loss | Exact / J | Exact / Share | Agreement / Gain | Agreement / Loss | Agreement / J | Agreement / Share | Unique / Gain | Unique / Loss | Unique / J | Unique / Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 9 | 484 | 0 | 0.00 | 0.484 | 70.357 | 0.050 | 0.94 | 1.289 | 63.358 | 0.051 | 1.02 |
| 12 | 11 | 378 | 0 | 0.00 | 0.583 | 54.643 | 0.058 | 1.09 | 1.669 | 49.920 | 0.057 | 1.16 |
| 24 | 15 | 269 | 5 | 10.42 | 1.045 | 39.264 | 0.552 | 10.46 | 2.067 | 36.307 | 0.482 | 9.70 |
| 48 | 23 | 186 | 3 | 6.25 | 1.150 | 24.783 | 0.223 | 4.22 | 2.425 | 23.233 | 0.203 | 4.09 |
| 96 | 21 | 93 | 4 | 8.33 | 0.878 | 10.994 | 0.204 | 3.87 | 1.750 | 11.273 | 0.187 | 3.77 |
| 192 | 16 | 43 | 3 | 6.25 | 0.681 | 4.674 | 0.259 | 4.91 | 1.405 | 5.566 | 0.234 | 4.71 |
| 288 | 6 | 13 | 2 | 4.17 | 0.404 | 1.669 | 0.118 | 2.24 | 0.624 | 1.988 | 0.115 | 2.31 |
| 336 | 0 | 0 | 0 | 0.00 | 0.000 | 0.000 | 0.000 | 0.00 | 0.000 | 0.000 | 0.000 | 0.00 |
| 360 | 1 | 3 | 1 | 2.08 | 0.218 | 0.205 | 0.218 | 4.13 | 0.185 | 0.558 | 0.185 | 3.72 |
| 372 | 7 | 4 | 6 | 12.50 | 0.298 | 0.249 | 0.283 | 5.37 | 0.445 | 0.750 | 0.433 | 8.71 |
| 384 | 7 | 8 | 6 | 12.50 | 0.457 | 0.456 | 0.388 | 7.35 | 0.499 | 1.866 | 0.434 | 8.74 |
| Any | 44 | 0 | 15 | 31.25 | 2.588 | 0.000 | 1.149 | 21.80 | 4.283 | 0.000 | 1.287 | 25.91 |
