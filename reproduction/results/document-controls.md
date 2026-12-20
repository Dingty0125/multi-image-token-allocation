# Masking, boosting and the extended document oracle

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Masking and boosting on two-page inputs.](#decomposed-levels)
- [Two ways from 101 to X.](#split-weights-main)
- [Does a rule cover more than half?](#decomposed-tests)

## decomposed-levels

**Masking and boosting on two-page inputs.** Scores and movements are in component-weighted ANLS points. Gain and loss use O as reference. $J$ gives shared positive credit with Hard. Share divides by Hard's gross gain. Refs and Groups count records and components with positive shared credit. The last three columns repeat the share for exact answers, correct previews and unrepeated inputs. All four shares are percentages. A11, A12 and A13 can inspect the answers.

| Rule | Score | Gain | Loss | J | Share | Refs | Groups | Exact | Correct | Unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 75.391 | 0.000 | 0.000 | 0.000 | 0.00 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| Hard | 77.846 | 4.916 | 2.461 | 4.916 | 100.00 | 70 | 51 | 100.00 | 100.00 | 100.00 |
| D | 73.815 | 0.444 | 2.021 | 0.340 | 6.92 | 10 | 10 | 10.42 | 7.61 | 7.04 |
| U | 75.353 | 0.157 | 0.195 | 0.000 | 0.00 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| Z | 74.015 | 0.489 | 1.866 | 0.425 | 8.64 | 10 | 10 | 12.50 | 7.35 | 8.74 |
| A11 | 79.612 | 4.220 | 0.000 | 1.263 | 25.68 | 27 | 25 | 31.25 | 21.80 | 25.91 |
| A12 | 79.623 | 4.232 | 0.000 | 1.274 | 25.92 | 28 | 26 | 31.25 | 22.06 | 26.15 |
| A13 | 79.623 | 4.232 | 0.000 | 1.274 | 25.92 | 28 | 26 | 31.25 | 22.06 | 26.15 |


## split-weights-main

**Two ways from 101 to X.** Mask zeros the partner multiplier. Boost raises the predicted one to $8/7$. X does both. Radius $r$ and flag range apply to net hits. Kept and Else follow [error-main](overview.md#error-main). Bold clears both checks among 15 tests ([split-weights-family](allocation.md#split-weights-family)).

| Change | Hits | r | Regrade | Kept | Else |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask minus 101 | **+84** | 41 | [28,126] | +6 | **+88** |
| X minus Boost | **+68** | 39 | [18,105] | +3 | **+77** |
| Boost minus 101 | +18 | 16 | [-34,60] | +1 | +12 |
| X minus Mask | +2 | 14 | [-48,43] | -2 | +1 |
| Interaction | -16 | 18 | [-108,77] | -3 | -11 |


## decomposed-tests

**Does a rule cover more than half?** The first six rows give $2J-G$ in ANLS points. D$-$U and D$-$Z compare $J$ directly. Active counts components with nonzero mean contrast. Radius gives the symmetric band. The flag range allows arbitrary scores at active ties or caps. Below and Through count absolute centered deviations strictly below and at most the selected radius. A direction requires both intervals to exclude zero on the same side.

| Rule | Active | Estimate | Radius | Band | Flag range | Below | Through | Sign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 49 | -4.236 | 2.401 | [-6.637,-1.835] | [-6.839,-0.912] | 119250 | 119251 | Below |
| U | 51 | -4.916 | 2.436 | [-7.353,-2.480] | [-8.054,-0.896] | 119250 | 119251 | Below |
| Z | 49 | -4.067 | 2.418 | [-6.485,-1.649] | [-7.118,-0.743] | 119250 | 119251 | Below |
| A11 | 49 | -2.391 | 2.467 | [-4.858,0.076] | [-4.365,5.912] | 119250 | 119251 | Open |
| A12 | 49 | -2.368 | 2.470 | [-4.838,0.103] | [-4.365,6.026] | 119250 | 119251 | Open |
| A13 | 49 | -2.368 | 2.470 | [-4.838,0.103] | [-4.365,6.131] | 119250 | 119251 | Open |
| D-U | 10 | 0.340 | 0.386 | [-0.046,0.726] | [-1.689,2.375] | 119250 | 119251 | Open |
| D-Z | 2 | -0.085 | 0.301 | [-0.385,0.216] | [-1.565,1.751] | 118938 | 119568 | Open |
