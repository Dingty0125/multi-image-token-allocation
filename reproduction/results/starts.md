# Paired photo and page readings

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Do the two controls change rank on the original questions?](#page-onset-primary)
- [Which success patterns move?](#page-onset-matrix)
- [Decomposing the change.](#page-onset-flow)
- [Where else do the controls differ?](#page-onset-overall)
- [Changing the eligibility or the records.](#page-onset-sets)
- [Allowing flagged grades to vary.](#page-onset-bounds)
- [How often do ties or caps affect this analysis?](#page-onset-flags)
- [Comparing earlier and current question-onward executions.](#page-onset-drift)
- [How much does a final period matter?](#page-period)
- [Does the ranking reverse under matched execution?](#photo-match-primary)
- [Successes on the designated answers.](#photo-match-counts)
- [Where do the gains move?](#photo-match-matrix)
- [Which movements change the lead?](#photo-match-flow)
- [Splitting the signed counts.](#photo-match-display)
- [What if we score the preview again?](#photo-match-preview)
- [Do the same requests improve?](#photo-match-members)
- [Which calls differ from Main?](#photo-match-execution)
- [Freeing flagged grades.](#photo-match-flags)
- [Changing the required agreement.](#photo-match-votes)
- [Do the controls answer both questions about one cue?](#photo-complements-counts)
- [How much of the change survives the stricter task?](#photo-complements-moves)
- [Allowing changes at tied steps and caps.](#photo-complements-flags)

## page-onset-primary

**Do the two controls change rank on the original questions?** A and E use study ANLS and exact string agreement. 7B and Smol use Qwen2.5-VL-7B and SmolVLM2-2.2B. Rows and Groups count records and components with a positive gain. $G$ and all three contrasts are points over the full panel. Positive $H$ favors M. The family has twelve contrasts. The dash marks a constant with no interval.

| Panel | Positive gain / Rows | Positive gain / Groups | G | Visual prefix P / H | Visual prefix P / 95% limits | Question Q / H | Question Q / 95% limits | Q minus P / Δ | Q minus P / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | 258 | 117 | 18.22 | -12.98 | [-16.60,-9.37] | -12.78 | [-16.63,-8.93] | 0.20 | [-2.07,2.48] |
| 7B E | 199 | 97 | 21.02 | -16.50 | [-21.13,-11.87] | -16.28 | [-20.81,-11.75] | 0.22 | [-2.09,2.54] |
| Smol A | 260 | 131 | 19.33 | -12.41 | [-15.79,-9.03] | -11.51 | [-14.88,-8.14] | 0.89 | [-1.28,3.07] |
| Smol E | 5 | 5 | 0.74 | -0.69 | [-1.74,0.36] | -0.69 | [-1.74,0.36] | 0.00 | — |


## page-onset-matrix

**Which success patterns move?** Rows give P and columns Q, with C and M denoting exclusive success. Left, raw lengths across 834 reference records. For E these are counts. Right, contributions to $G$ in points, equally weighting the 173 components. The grand total of each right block is the corresponding $G$ in [page-onset-primary](starts.md#page-onset-primary) up to rounding.

| Panel | P | Q, integrated credit / Neither | Q, integrated credit / C | Q, integrated credit / M | Q, integrated credit / Both | Q, integrated credit / Total | Q, contributions in points / Neither | Q, contributions in points / C | Q, contributions in points / M | Q, contributions in points / Both | Q, contributions in points / Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | Neither | 8.07 | 4.95 | 0.00 | 0.71 | 13.73 | 0.87 | 0.66 | 0.00 | 0.14 | 1.67 |
|  | C | 10.70 | 106.96 | 0.21 | 7.62 | 125.49 | 1.11 | 11.52 | 0.06 | 0.68 | 13.37 |
|  | M | 1.00 | 0.22 | 1.35 | 1.20 | 3.78 | 0.08 | 0.01 | 0.19 | 0.10 | 0.39 |
|  | Both | 0.10 | 8.25 | 2.50 | 9.34 | 20.19 | 0.01 | 1.24 | 0.40 | 1.15 | 2.80 |
| 7B E | Neither | 7.00 | 7.00 | 0.00 | 0.00 | 14.00 | 0.64 | 0.86 | 0.00 | 0.00 | 1.50 |
|  | C | 13.00 | 142.00 | 0.00 | 7.00 | 162.00 | 1.19 | 15.25 | 0.00 | 0.68 | 17.13 |
|  | M | 1.00 | 2.00 | 2.00 | 1.00 | 6.00 | 0.08 | 0.24 | 0.24 | 0.06 | 0.62 |
|  | Both | 0.00 | 6.00 | 3.00 | 8.00 | 17.00 | 0.00 | 0.62 | 0.45 | 0.70 | 1.77 |
| Smol A | Neither | 14.83 | 4.19 | 1.66 | 0.00 | 20.68 | 1.65 | 0.61 | 0.09 | 0.00 | 2.35 |
|  | C | 8.44 | 82.83 | 0.27 | 7.29 | 98.83 | 1.20 | 10.60 | 0.03 | 1.04 | 12.88 |
|  | M | 0.20 | 1.08 | 2.47 | 0.17 | 3.91 | 0.03 | 0.09 | 0.33 | 0.02 | 0.47 |
|  | Both | 2.66 | 7.20 | 1.46 | 11.73 | 23.05 | 0.91 | 0.99 | 0.34 | 1.40 | 3.63 |
| Smol E | Neither | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.05 | 0.00 | 0.00 | 0.00 | 0.05 |
|  | C | 0.00 | 4.00 | 0.00 | 0.00 | 4.00 | 0.00 | 0.69 | 0.00 | 0.00 | 0.69 |
|  | M | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
|  | Both | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |


## page-onset-flow

**Decomposing the change.** All uses every gain. One way excludes thresholds also met by the reversed joint allocation. Move sums off-diagonal mass in points. F is C alone to M alone and R the reverse. Rest is $\Delta$ less the direct contribution $2(\mathrm{F}-\mathrm{R})$. In and Out give arrivals at and departures from both. Net sums the signed changes involving both. Adding the analogous term for neither recovers Rest before rounding.

| Panel | Gains | Move | Direct switches / F | Direct switches / R | Direct switches / 2(F-R) | Rest | Involving both / In | Involving both / Out | Involving both / Net | Neither | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | All | 4.49 | 0.06 | 0.01 | 0.10 | 0.11 | 0.91 | 1.65 | -0.26 | 0.36 | 0.20 |
| 7B A | One way | 3.81 | 0.06 | 0.01 | 0.10 | 0.05 | 0.74 | 1.26 | -0.20 | 0.25 | 0.15 |
| 7B E | All | 4.19 | 0.00 | 0.24 | -0.48 | 0.71 | 0.74 | 1.07 | 0.45 | 0.25 | 0.22 |
| 7B E | One way | 3.92 | 0.00 | 0.24 | -0.48 | 0.78 | 0.74 | 0.90 | 0.62 | 0.16 | 0.30 |
| Smol A | All | 5.35 | 0.03 | 0.09 | -0.13 | 1.02 | 1.06 | 2.24 | 0.36 | 0.66 | 0.89 |
| Smol A | One way | 4.73 | 0.03 | 0.09 | -0.13 | 0.77 | 0.89 | 2.08 | 0.34 | 0.43 | 0.64 |
| Smol E | All | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Smol E | One way | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |


## page-onset-overall

**Where else do the controls differ?** All thresholds compares M and C on the complete grade scale. Outside gains subtracts $H$ at each start. Both differences take Q minus P. Earlier Q uses the historical grid alone. Drift is current minus earlier $H$(Q). Per gain reports $100H/G$. Other columns are points over the full panel.

| Panel | All thresholds / P | All thresholds / Q | All thresholds / Diff. | Outside gains / P | Outside gains / Q | Outside gains / Diff. | Earlier Q and drift / G | Earlier Q and drift / H | Earlier Q and drift / Drift | Per gain / P | Per gain / Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | -11.23 | -10.67 | 0.56 | 1.76 | 2.11 | 0.36 | 17.97 | -12.89 | 0.11 | -71.26 | -70.14 |
| 7B E | -14.74 | -14.13 | 0.61 | 1.76 | 2.15 | 0.39 | 20.97 | -16.49 | 0.21 | -78.53 | -77.46 |
| Smol A | -14.10 | -13.76 | 0.34 | -1.69 | -2.25 | -0.56 | 18.95 | -11.72 | 0.21 | -64.19 | -59.56 |
| Smol E | -4.91 | -5.63 | -0.72 | -4.22 | -4.94 | -0.72 | 0.90 | -0.67 | -0.02 | -92.93 | -92.93 |


## page-onset-sets

**Changing the eligibility or the records.** One way raises the baseline to at least the grade on the opposite allocation, retaining the full denominator. Merge averages each arm's grades over repeated references before forming contrasts. Drop excludes all six repeated records. First and Any omit records with a relevant tie or cap ([page-onset-flags](starts.md#page-onset-flags)). Rows, Groups and Gain count records retained, components retained and records with positive gain. Recompute weights in each row. The final seven columns are in points.

| Panel | Check | Size / Rows | Size / Groups | Size / Gain | Gains and signed contributions / G | Gains and signed contributions / H(P) | Gains and signed contributions / H(Q) | Gains and signed contributions / Δ | Transitions / Move | Transitions / F | Transitions / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | One way | 834 | 173 | 234 | 15.53 | -11.11 | -10.97 | 0.15 | 3.81 | 0.06 | 0.01 |
| 7B A | Merge | 831 | 173 | 257 | 18.20 | -12.95 | -12.75 | 0.20 | 4.49 | 0.06 | 0.01 |
| 7B A | Drop | 828 | 173 | 256 | 18.16 | -12.92 | -12.71 | 0.20 | 4.49 | 0.06 | 0.01 |
| 7B A | First | 733 | 173 | 224 | 18.02 | -13.66 | -13.07 | 0.60 | 4.24 | 0.06 | 0.02 |
| 7B A | Any | 641 | 171 | 180 | 17.73 | -14.03 | -12.96 | 1.07 | 3.92 | 0.00 | 0.02 |
| 7B E | One way | 834 | 173 | 181 | 19.32 | -15.25 | -14.95 | 0.30 | 3.92 | 0.00 | 0.24 |
| 7B E | Merge | 831 | 173 | 198 | 20.98 | -16.47 | -16.25 | 0.22 | 4.19 | 0.00 | 0.24 |
| 7B E | Drop | 828 | 173 | 197 | 20.94 | -16.43 | -16.21 | 0.22 | 4.19 | 0.00 | 0.24 |
| 7B E | First | 733 | 173 | 173 | 20.77 | -17.57 | -17.07 | 0.50 | 3.74 | 0.00 | 0.25 |
| 7B E | Any | 641 | 171 | 144 | 20.61 | -17.96 | -17.09 | 0.87 | 3.40 | 0.00 | 0.26 |
| Smol A | One way | 834 | 173 | 241 | 16.63 | -10.30 | -9.66 | 0.64 | 4.73 | 0.03 | 0.09 |
| Smol A | Merge | 831 | 173 | 259 | 19.34 | -12.43 | -11.52 | 0.90 | 5.36 | 0.03 | 0.09 |
| Smol A | Drop | 828 | 173 | 258 | 19.35 | -12.45 | -11.54 | 0.91 | 5.38 | 0.03 | 0.09 |
| Smol A | First | 747 | 172 | 234 | 18.74 | -12.35 | -11.90 | 0.46 | 5.01 | 0.03 | 0.09 |
| Smol A | Any | 540 | 162 | 170 | 19.57 | -12.99 | -12.78 | 0.22 | 3.97 | 0.05 | 0.14 |
| Smol E | One way | 834 | 173 | 5 | 0.74 | -0.69 | -0.69 | 0.00 | 0.00 | 0.00 | 0.00 |
| Smol E | Merge | 831 | 173 | 5 | 0.74 | -0.69 | -0.69 | 0.00 | 0.00 | 0.00 | 0.00 |
| Smol E | Drop | 828 | 173 | 5 | 0.74 | -0.69 | -0.69 | 0.00 | 0.00 | 0.00 | 0.00 |
| Smol E | First | 747 | 172 | 5 | 0.75 | -0.69 | -0.69 | 0.00 | 0.00 | 0.00 | 0.00 |
| Smol E | Any | 540 | 162 | 4 | 0.86 | -0.86 | -0.86 | 0.00 | 0.00 | 0.00 | 0.00 |


## page-onset-bounds

**Allowing flagged grades to vary.** Fixed-panel outer ranges in points. First and Any free the corresponding readings, preserve the common anchors and recompute eligibility on all 834 records. Entries bound one quantity at a time. The extrema for different columns can require different assignments.

| Panel | Free | H(P) | H(Q) | Δ | Move | F | R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B A | First | [-13.66,-11.50] | [-13.42,-10.99] | [-1.33,2.16] | [3.97,6.73] | [0.06,0.19] | [0.01,0.18] |
| 7B A | Any | [-15.21,-9.50] | [-14.87,-9.11] | [-4.20,5.16] | [3.00,9.83] | [0.00,0.43] | [0.01,0.23] |
| 7B E | First | [-17.18,-14.83] | [-17.05,-14.47] | [-1.43,1.96] | [3.55,6.16] | [0.00,0.13] | [0.24,0.40] |
| 7B E | Any | [-18.04,-13.11] | [-18.30,-12.22] | [-3.76,4.48] | [2.67,9.02] | [0.00,0.32] | [0.24,0.45] |
| Smol A | First | [-12.89,-11.17] | [-12.51,-10.66] | [-1.14,1.91] | [4.77,6.85] | [0.03,0.35] | [0.09,0.29] |
| Smol A | Any | [-15.04,-7.43] | [-14.56,-7.68] | [-6.16,6.35] | [3.17,11.45] | [0.03,0.88] | [0.09,0.78] |
| Smol E | First | [-0.97,-0.21] | [-0.88,-0.42] | [-0.67,0.55] | [0.00,0.48] | [0.00,0.28] | [0.00,0.19] |
| Smol E | Any | [-2.40,1.13] | [-1.93,0.55] | [-3.07,2.95] | [0.00,3.51] | [0.00,0.57] | [0.00,0.60] |


## page-onset-flags

**How often do ties or caps affect this analysis?** Cap indicates no stop by decision 32. Tie 1 and Tie any mark ties at the first or any active decision. First and Any include caps as well. The two blocks count 18 and six readings per input. The latter uses B and O once and each control twice. Calls count flagged readings. The other columns count affected units out of 831 physical inputs, 834 reference records and 173 components.

| Reader | Flag | Both grids / Calls | Both grids / Inputs | Both grids / Rows | Both grids / Groups | Shared anchors and four controls / Calls | Shared anchors and four controls / Inputs | Shared anchors and four controls / Rows | Shared anchors and four controls / Groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | Cap | 20 | 10 | 10 | 8 | 7 | 4 | 4 | 3 |
| 7B | Tie 1 | 445 | 238 | 238 | 117 | 137 | 97 | 97 | 67 |
| 7B | Tie any | 1031 | 437 | 437 | 151 | 290 | 192 | 192 | 96 |
| 7B | First | 465 | 246 | 246 | 117 | 144 | 101 | 101 | 67 |
| 7B | Any | 1043 | 439 | 439 | 151 | 295 | 193 | 193 | 96 |
| Smol | Cap | 154 | 68 | 68 | 45 | 37 | 19 | 19 | 17 |
| Smol | Tie 1 | 249 | 171 | 172 | 98 | 77 | 71 | 72 | 52 |
| Smol | Tie any | 1544 | 599 | 601 | 166 | 410 | 285 | 286 | 132 |
| Smol | First | 393 | 219 | 220 | 109 | 110 | 86 | 87 | 61 |
| Smol | Any | 1669 | 609 | 611 | 166 | 442 | 293 | 294 | 134 |


## page-onset-drift

**Comparing earlier and current question-onward executions.** Count disagreements per field in $834\times9$ entries, then count affected records and components. Text compares stripped answers, Length counts active decisions, Gap compares first-step top-two differences and Tie compares their zero indicators. The analysis of timing uses only the newly paired execution.

| Reader | Unit | Text | ANLS | Exact | Length | Gap | Tie | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | Entries | 316 | 105 | 38 | 234 | 3568 | 213 | 1 |
| 7B | Records | 240 | 98 | 36 | 191 | 828 | 170 | 1 |
| 7B | Groups | 117 | 73 | 33 | 107 | 173 | 92 | 1 |
| Smol | Entries | 561 | 142 | 15 | 400 | 4747 | 166 | 18 |
| Smol | Records | 392 | 126 | 15 | 310 | 834 | 141 | 17 |
| Smol | Groups | 144 | 84 | 10 | 135 | 173 | 86 | 16 |


## page-period

**How much does a final period matter?** Post hoc. Left, original ANLS gains. End counts joint predictions ending in an ASCII period. Match counts previously inexact ones that match after deleting one final period on the prediction alone and trimming exposed whitespace. Right, trim predictions and references alike and recompute every contrast. The first four counts give records with joint credit, positive gains, components with gains and gains on records that also improved by original ANLS. The final four columns use points on the full panel.

| Reader | Original ANLS gains / Count | Original ANLS gains / End | Original ANLS gains / Match | Grade | After trimming both sides / $o{>}0$ | After trimming both sides / Rows | After trimming both sides / Groups | After trimming both sides / Shared | After trimming both sides / G | After trimming both sides / H(P) | After trimming both sides / H(Q) | After trimming both sides / Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 258 | 10 | 1 | A | 656 | 257 | 117 | 257 | 18.22 | -12.95 | -12.87 | 0.08 |
|  |  |  |  | E | 525 | 200 | 98 | 200 | 21.24 | -16.73 | -16.50 | 0.22 |
| Smol | 260 | 259 | 139 | A | 476 | 267 | 133 | 255 | 21.02 | -13.26 | -12.62 | 0.64 |
|  |  |  |  | E | 278 | 144 | 92 | 143 | 18.54 | -13.27 | -13.06 | 0.21 |


## photo-match-primary

**Does the ranking reverse under matched execution?** Panel and Gains count pairs and requests, first in the panel and then with a positive gain. The level columns report $H$ in points over all requests. Change takes Q minus P. All six limits use one whole-pair family. Positive values favor M over C.

| Photos | Panel / Pairs | Panel / Rows | Gains / Pairs | Gains / Rows | Visual prefix / H<sub>P</sub> | Visual prefix / 95% limits | Question / H<sub>Q</sub> | Question / 95% limits | Change / Δ | Change / 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 136 | 1088 | 76 | 131 | -5.42 | [-8.09,-2.76] | 3.68 | [1.16,6.19] | 9.10 | [5.82,12.38] |
| Single | 157 | 628 | 65 | 87 | -7.17 | [-10.23,-4.10] | 3.66 | [0.81,6.51] | 10.83 | [6.51,15.15] |


## photo-match-counts

**Successes on the designated answers.** Main and Exchange differ in batch position throughout the prefix and subsequent reading. Earlier gives the previous separate executions at the same width and predicted directions. Each row uses its own B and O to identify gains. The last four columns include joint successes in both controls.

| Photos | Reading | Successes on all requests / B | Successes on all requests / O | Successes on all requests / M<sub>P</sub> | Successes on all requests / C<sub>P</sub> | Successes on all requests / M<sub>Q</sub> | Successes on all requests / C<sub>Q</sub> | Gains | Successes on gains / M<sub>P</sub> | Successes on gains / C<sub>P</sub> | Successes on gains / M<sub>Q</sub> | Successes on gains / C<sub>Q</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Main | 677 | 751 | 709 | 735 | 803 | 592 | 131 | 47 | 106 | 98 | 58 |
| Familiar | Exchange | 677 | 751 | 709 | 735 | 803 | 592 | 131 | 47 | 106 | 98 | 58 |
| Familiar | Earlier | 679 | 757 | 704 | 737 | 803 | 593 | 134 | 45 | 107 | 100 | 55 |
| Single | Main | 374 | 426 | 394 | 413 | 436 | 327 | 87 | 26 | 71 | 57 | 34 |
| Single | Exchange | 374 | 426 | 394 | 413 | 436 | 327 | 87 | 26 | 71 | 57 | 34 |


## photo-match-matrix

**Where do the gains move?** Counts on the primary layout. Rows use P and columns Q. C and M mean that only the indicated control succeeds. Neither and Both refer to the two controls. Every entry has B wrong and O right.

| Photos | At P | At Q / Neither | At Q / C | At Q / M | At Q / Both | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Neither | 5 | 1 | 9 | 0 | 15 |
|  | C | 6 | 16 | 22 | 25 | 69 |
|  | M | 1 | 1 | 7 | 1 | 10 |
|  | Both | 0 | 3 | 23 | 11 | 37 |
| Single | Neither | 4 | 3 | 6 | 0 | 13 |
|  | C | 13 | 8 | 16 | 11 | 48 |
|  | M | 0 | 0 | 3 | 0 | 3 |
|  | Both | 1 | 1 | 10 | 11 | 23 |


## photo-match-flow

**Which movements change the lead?** All uses every gain. One way removes gains also solved by the reversed O. Moves counts requests off the diagonal and the number of pairs involved. F goes from C alone to M alone and R the reverse. Direct net is $2(\mathrm F-\mathrm R)$. Other counts the remaining moves and their signed contribution. Each signed count is M successes minus C successes or its change from P to Q.

| Photos | Rule | Gains | Moves / Rows | Moves / Pairs | Direct / F | Direct / R | Direct / Net | Other / Rows | Other / Net | Signed counts / P | Signed counts / Q | Signed counts / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | All | 131 | 92 | 62 | 22 | 1 | +42 | 69 | +57 | -59 | +40 | +99 |
| Familiar | One way | 120 | 84 | 57 | 20 | 1 | +38 | 63 | +55 | -51 | +42 | +93 |
| Single | All | 87 | 61 | 49 | 16 | 0 | +32 | 45 | +36 | -45 | +23 | +68 |
| Single | One way | 80 | 57 | 46 | 15 | 0 | +30 | 42 | +33 | -42 | +21 | +63 |


## photo-match-display

**Splitting the signed counts.** Move counts gains that change cell. The two blocks on the right show M minus C within gains and across the whole subset. Original and Reversed refer to image order. P first and Q first record which nine rows precede the others. Hit and Miss refer to the preview, with a pair in both subsets if it has both outcomes. Unique excludes pairs with repeated base questions in the earlier inventory. Exchange uses the full opposite batch layout. Every other row uses the primary layout. These overlapping subsets are descriptive.

| Photos | Subset | Coverage / Pairs | Coverage / Rows | Coverage / Gains | Coverage / Move | On gains / P | On gains / Q | On gains / Q-P | Overall / P | Overall / Q | Overall / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | All | 136 | 1088 | 131 | 92 | -59 | +40 | +99 | -26 | +211 | +237 |
| Familiar | Original | 136 | 544 | 59 | 43 | -30 | +15 | +45 | -17 | +98 | +115 |
| Familiar | Reversed | 136 | 544 | 72 | 49 | -29 | +25 | +54 | -9 | +113 | +122 |
| Familiar | P first | 68 | 544 | 67 | 44 | -25 | +20 | +45 | -16 | +92 | +108 |
| Familiar | Q first | 68 | 544 | 64 | 48 | -34 | +20 | +54 | -10 | +119 | +129 |
| Familiar | Positive | 136 | 544 | 45 | 29 | -28 | +5 | +33 | -21 | +63 | +84 |
| Familiar | Negative | 136 | 544 | 86 | 63 | -31 | +35 | +66 | -5 | +148 | +153 |
| Familiar | Hit | 134 | 1030 | 128 | 91 | -58 | +43 | +101 | -42 | +215 | +257 |
| Familiar | Miss | 13 | 58 | 3 | 1 | -1 | -3 | -2 | +16 | -4 | -20 |
| Familiar | Unique | 133 | 1064 | 131 | 92 | -59 | +40 | +99 | -27 | +205 | +232 |
| Familiar | Exchange | 136 | 1088 | 131 | 92 | -59 | +40 | +99 | -26 | +211 | +237 |
| Single | All | 157 | 628 | 87 | 61 | -45 | +23 | +68 | -19 | +109 | +128 |
| Single | Original | 157 | 314 | 49 | 33 | -23 | +12 | +35 | -11 | +61 | +72 |
| Single | Reversed | 157 | 314 | 38 | 28 | -22 | +11 | +33 | -8 | +48 | +56 |
| Single | P first | 79 | 316 | 45 | 33 | -26 | +14 | +40 | -16 | +52 | +68 |
| Single | Q first | 78 | 312 | 42 | 28 | -19 | +9 | +28 | -3 | +57 | +60 |
| Single | Positive | 157 | 314 | 38 | 27 | -24 | +2 | +26 | -12 | +29 | +41 |
| Single | Negative | 157 | 314 | 49 | 34 | -21 | +21 | +42 | -7 | +80 | +87 |
| Single | Hit | 147 | 586 | 87 | 61 | -45 | +23 | +68 | -33 | +125 | +158 |
| Single | Miss | 11 | 42 | 0 | 0 | 0 | 0 | 0 | +14 | -16 | -30 |
| Single | Exchange | 157 | 628 | 87 | 61 | -45 | +23 | +68 | -19 | +109 | +128 |


## photo-match-preview

**What if we score the preview again?** Main uses the original decisions on Familiar and the new decisions on Single. Fresh uses new scores on both, so the two Single rows agree by design. Second counts choices of the second displayed image. Wrong selections use annotations only to check the decisions, with separate columns for each display order. Signed counts are on the gains for the indicated choices.

| Photos | Scores | Second | Ties | Wrong selections / Total | Wrong selections / Orig. | Wrong selections / Rev. | Gains | Signed counts / P | Signed counts / Q | Signed counts / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Main | 542 | 4 | 58 | 29 | 29 | 131 | -59 | +40 | +99 |
| Familiar | Fresh | 542 | 4 | 58 | 29 | 29 | 131 | -59 | +40 | +99 |
| Single | Main | 312 | 4 | 42 | 21 | 21 | 87 | -45 | +23 | +68 |
| Single | Fresh | 312 | 4 | 42 | 21 | 21 | 87 | -45 | +23 | +68 |


## photo-match-members

**Do the same requests improve?** Kept counts gains in both readings. Lost and Added count gains specific to the first and second reading, respectively. Other requests have no gain in either reading. Fresh changes only the preview scores used to select entries from the new primary grid.

| Photos | Comparison | Kept | Lost | Added | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | Main to exchange | 131 | 0 | 0 | 957 |
| Familiar | Main to fresh | 131 | 0 | 0 | 957 |
| Familiar | Earlier to main | 129 | 5 | 2 | 952 |
| Single | Main to exchange | 87 | 0 | 0 | 541 |
| Single | Main to fresh | 87 | 0 | 0 | 541 |


## photo-match-execution

**Which calls differ from Main?** Swap exchanges P and Q. Earlier uses separate runs. Nonunit takes the twelve off-diagonal cells. Selected takes six calls with B and O once each. Gap, Tie and Logits refer to the first step, IDs, Gaps and Any tie to all active steps. Dashes mark unavailable fields.

| Photos | Versus | Set | Calls | Common fields / Text | Common fields / Len. | Common fields / Cap | Common fields / Gap | Common fields / Tie | Common fields / Grade | Paired execution only / IDs | Paired execution only / Gaps | Paired execution only / Any | Paired execution only / Logits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | Swap | All | 19584 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Familiar | Swap | Nonunit | 13056 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Familiar | Swap | Selected | 6528 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Familiar | Earlier | All | 19584 | 127 | 25 | 0 | 7799 | 261 | 89 | — | — | — | — |
| Familiar | Earlier | Nonunit | 13056 | 87 | 19 | 0 | 5311 | 181 | 59 | — | — | — | — |
| Familiar | Earlier | Selected | 6528 | 46 | 8 | 0 | 2635 | 95 | 34 | — | — | — | — |
| Single | Swap | All | 11304 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Single | Swap | Nonunit | 7536 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Single | Swap | Selected | 3768 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |


## photo-match-flags

**Freeing flagged grades.** Mark caps and ties at the first or any active step among six calls per request in Main. Allow either binary grade on marked calls, keeping B and O matched across starts. Recompute gains. Each interval gives attainable count extrema for that column separately.

| Photos | Flags | Affected / Calls | Affected / Rows | Affected / Pairs | Permitted totals / Gains | Permitted totals / P | Permitted totals / Q | Permitted totals / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | First | 108 | 100 | 64 | [123.00,146.00] | [-73.00,-46.00] | [29.00,53.00] | [79.00,122.00] |
| Familiar | Any | 117 | 104 | 66 | [123.00,148.00] | [-74.00,-45.00] | [28.00,54.00] | [78.00,123.00] |
| Single | First | 67 | 58 | 47 | [86.00,98.00] | [-54.00,-40.00] | [18.00,31.00] | [60.00,83.00] |
| Single | Any | 73 | 62 | 48 | [86.00,99.00] | [-54.00,-40.00] | [16.00,31.00] | [58.00,83.00] |


## photo-match-votes

**Changing the required agreement.** Require at least $k$ matches to nonempty normalized answers out of ten. Compare gains against the designated grade. The last six columns show observed signed counts and ranges freeing all active ties and caps as in [photo-match-flags](starts.md#photo-match-flags).

| Photos | k | Total | Gains / Kept | Gains / Lost | Gains / Added | Signed counts / P | Signed counts / Q | Signed counts / Q-P | Free any flags / P | Free any flags / Q | Free any flags / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 1 | 103 | 92 | 39 | 11 | -47 | +36 | +83 | [-59.00,-39.00] | [29.00,41.00] | [69.00,99.00] |
| Familiar | 2 | 126 | 120 | 11 | 6 | -55 | +49 | +104 | [-68.00,-44.00] | [39.00,57.00] | [86.00,122.00] |
| Familiar | 3 | 127 | 125 | 6 | 2 | -56 | +44 | +100 | [-72.00,-43.00] | [33.00,56.00] | [81.00,123.00] |
| Familiar | 4 | 130 | 128 | 3 | 2 | -57 | +43 | +100 | [-73.00,-43.00] | [31.00,56.00] | [79.00,124.00] |
| Familiar | 5 | 131 | 131 | 0 | 0 | -59 | +40 | +99 | [-74.00,-45.00] | [28.00,54.00] | [78.00,123.00] |
| Familiar | 6 | 127 | 127 | 4 | 0 | -55 | +38 | +93 | [-69.00,-43.00] | [29.00,51.00] | [76.00,116.00] |
| Familiar | 7 | 122 | 122 | 9 | 0 | -52 | +38 | +90 | [-66.00,-40.00] | [29.00,51.00] | [73.00,113.00] |
| Familiar | 8 | 111 | 111 | 20 | 0 | -47 | +35 | +82 | [-61.00,-35.00] | [26.00,47.00] | [65.00,104.00] |
| Familiar | 9 | 99 | 99 | 32 | 0 | -43 | +30 | +73 | [-54.00,-33.00] | [22.00,38.00] | [57.00,90.00] |
| Familiar | 10 | 70 | 70 | 61 | 0 | -31 | +23 | +54 | [-39.00,-27.00] | [17.00,28.00] | [45.00,66.00] |
| Single | 1 | 82 | 68 | 19 | 14 | -39 | +18 | +57 | [-44.00,-33.00] | [14.00,23.00] | [48.00,65.00] |
| Single | 2 | 87 | 76 | 11 | 11 | -45 | +18 | +63 | [-51.00,-38.00] | [13.00,24.00] | [52.00,73.00] |
| Single | 3 | 90 | 83 | 4 | 7 | -48 | +21 | +69 | [-56.00,-41.00] | [15.00,29.00] | [57.00,83.00] |
| Single | 4 | 84 | 84 | 3 | 0 | -42 | +24 | +66 | [-51.00,-37.00] | [18.00,32.00] | [57.00,81.00] |
| Single | 5 | 87 | 87 | 0 | 0 | -45 | +23 | +68 | [-54.00,-40.00] | [16.00,31.00] | [58.00,83.00] |
| Single | 6 | 80 | 80 | 7 | 0 | -39 | +22 | +61 | [-47.00,-36.00] | [15.00,28.00] | [52.00,74.00] |
| Single | 7 | 71 | 71 | 16 | 0 | -36 | +22 | +58 | [-44.00,-33.00] | [16.00,28.00] | [50.00,71.00] |
| Single | 8 | 61 | 61 | 26 | 0 | -31 | +18 | +49 | [-38.00,-28.00] | [14.00,23.00] | [43.00,60.00] |
| Single | 9 | 52 | 52 | 35 | 0 | -27 | +17 | +44 | [-31.00,-23.00] | [15.00,22.00] | [39.00,52.00] |
| Single | 10 | 39 | 39 | 48 | 0 | -18 | +12 | +30 | [-20.00,-15.00] | [11.00,14.00] | [27.00,33.00] |


## photo-complements-counts

**Do the controls answer both questions about one cue?** One requires both clauses on one display, Both requires them in both orders. A cue gives two items under One and one under Both. Main and Swap are the primary and exchanged batch layouts. The first block counts successful items in the complete panel. The last block restricts counts to gains on that row. All grades use the designated answer.

| Photos | Orders | Run | Items | Successes on all items / B | Successes on all items / O | Successes on all items / M<sub>P</sub> | Successes on all items / C<sub>P</sub> | Successes on all items / M<sub>Q</sub> | Successes on all items / C<sub>Q</sub> | Gains | Successes on gains / M<sub>P</sub> | Successes on gains / C<sub>P</sub> | Successes on gains / M<sub>Q</sub> | Successes on gains / C<sub>Q</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | One | Main | 544 | 188 | 259 | 215 | 249 | 313 | 143 | 102 | 31 | 85 | 82 | 38 |
| Familiar | One | Swap | 544 | 188 | 259 | 215 | 249 | 313 | 143 | 102 | 31 | 85 | 82 | 38 |
| Familiar | Both | Main | 272 | 61 | 100 | 73 | 99 | 137 | 39 | 53 | 13 | 45 | 48 | 15 |
| Familiar | Both | Swap | 272 | 61 | 100 | 73 | 99 | 137 | 39 | 53 | 13 | 45 | 48 | 15 |
| Single | One | Main | 314 | 96 | 142 | 112 | 135 | 151 | 64 | 66 | 19 | 53 | 42 | 17 |
| Single | One | Swap | 314 | 96 | 142 | 112 | 135 | 151 | 64 | 66 | 19 | 53 | 42 | 17 |
| Single | Both | Main | 157 | 31 | 51 | 39 | 54 | 61 | 17 | 28 | 11 | 25 | 20 | 4 |
| Single | Both | Swap | 157 | 31 | 51 | 39 | 54 | 61 | 17 | 28 | 11 | 25 | 20 | 4 |


## photo-complements-moves

**How much of the change survives the stricter task?** Pairs counts image pairs supplying at least one gained item. No B counts gains for which B misses every constituent question. Moved counts gained items that change state. F and R give the two directions of direct switch as in [photo-match-flow](starts.md#photo-match-flow). Signed counts compare M to C within the gained items.

| Photos | Orders | Run | Gains / Items | Gains / Pairs | Gains / No B | Movement / Moved | Movement / F | Movement / R | Signed counts / P | Signed counts / Q | Signed counts / Q-P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | One | Main | 102 | 60 | 5 | 75 | 25 | 0 | -54 | 44 | 98 |
| Familiar | One | Swap | 102 | 60 | 5 | 75 | 25 | 0 | -54 | 44 | 98 |
| Familiar | Both | Main | 53 | 43 | 1 | 46 | 19 | 0 | -32 | 33 | 65 |
| Familiar | Both | Swap | 53 | 43 | 1 | 46 | 19 | 0 | -32 | 33 | 65 |
| Single | One | Main | 66 | 55 | 6 | 49 | 16 | 0 | -34 | 25 | 59 |
| Single | One | Swap | 66 | 55 | 6 | 49 | 16 | 0 | -34 | 25 | 59 |
| Single | Both | Main | 28 | 28 | 0 | 23 | 7 | 0 | -14 | 16 | 30 |
| Single | Both | Swap | 28 | 28 | 0 | 23 | 7 | 0 | -14 | 16 | 30 |


## photo-complements-flags

**Allowing changes at tied steps and caps.** Marked counts items with at least one such call among the six distinct readings of a constituent question in Main. Optimize each count separately. The last block compares observed item gain sets across layouts. Other counts items that improve in neither.

| Photos | Orders | Marked | Allowing grade changes in Main / Gains | Allowing grade changes in Main / P | Allowing grade changes in Main / Q | Allowing grade changes in Main / Q-P | Main to Swap / Kept | Main to Swap / Lost | Main to Swap / Added | Main to Swap / Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | One | 97 | [96.00,118.00] | [-64.00,-40.00] | [34.00,56.00] | [78.00,116.00] | 102 | 0 | 0 | 442 |
| Familiar | Both | 85 | [50.00,56.00] | [-36.00,-26.00] | [28.00,36.00] | [55.00,71.00] | 53 | 0 | 0 | 219 |
| Single | One | 55 | [65.00,74.00] | [-42.00,-30.00] | [21.00,32.00] | [52.00,73.00] | 66 | 0 | 0 | 248 |
| Single | Both | 48 | [27.00,31.00] | [-17.00,-12.00] | [13.00,19.00] | [25.00,36.00] | 28 | 0 | 0 | 129 |
