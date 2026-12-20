# Which membership effects are unavoidable?

Run `python -m analysis.gain_turnover` on the [paired receipt records](RANK_RECOVERY.md), or append `--data work/graded` for freshly graded measurements. There are 24 separate tables. The two readers, two schedules, three priority rules and two grades reuse data. The bounds apply to each table separately. They describe information lost when results are pooled. They do not measure sampling variability.

## What the margins tell us

There are n requests at both low and high width. On a gain, balance B fails and the joint change O succeeds. Give that gain a label d equal to M minus C, where M changes only nominal weights and C changes retained sites at equal image totals. At each width write g for the gain count and h for the sum of gain labels. Write D for the sum of the changes in d on gains present at both widths. Entering labels minus departing labels contribute E. Thus the change h at high minus h at low equals D+E. Divide all signed counts by n for changes in the recovery statistic H.

Suppose each endpoint's histogram is known, with no information about matching, groups or overlap. Let U have at least as many gains as V. Take U to be high if the counts tie. The sign of E is strictly forced exactly when

    |h_U| > g_V.

When forced, at least |h_U|−g_V units follow the sign of h_U if U is high and the opposite sign if U is low. The guarantee is exact. It also holds if the disclosure contains just n and the two pairs (g,h).

For the proof take U high. Each of V's gains can contribute at most one signed unit to the difference between h_U and E. A shared gain contributes its high label, a departing gain its low label. Hence E lies between h_U−g_V and h_U+g_V. If forced, match all g_V gains against exclusive gains in U with the indicated sign. This achieves equality at the closer limit. Otherwise match to the g_V largest labels in U. Their sum is at least h_U. Matching to the smallest instead gives a sum at most h_U. Thus some pairing yields E at most zero and some pairing yields E at least zero. These may be different pairings. Exchanging widths changes the sign. The converse can fail if the overlap or group tables are also supplied.

## Bounds with other information

An unrestricted quick bound for D is

    −min(g_L+h_L, g_H−h_H) ≤ D ≤ min(g_L−h_L, g_H+h_H).

Each shared change is at most one minus its low label and at most one plus its high label. Summing each nonnegative bound over all gains at the corresponding width gives the upper bound. Negate labels for the lower bound. These endpoints may be loose.

Let k be the overlap count. On k common gains the largest sum among all assignments consistent with (g,h) is min(k,g+h−k). The k labels can contribute at most k, and the remaining g−k labels can contribute at least −(g−k). Either set all k labels to one or set all remaining labels to minus one, according to the tighter bound. Zeros make the required total attainable. If the full histogram is known, add the number of positive labels as a third argument to the minimum. Sorting labels and selecting the largest k achieves it. Negating labels gives the minimum. A negative upper endpoint is possible.

Combine the high maximum with the low minimum and conversely. Each choice is feasible because the common sets can be chosen independently and paired in any order. Allocate disjoint residual sets to departing and entering gains. Assign non-gains and both types of neutral gain their original subcategories whenever histograms are disclosed. Optimize over every integer k from max(0,g_L+g_H−n) through min(g_L,g_H), or retain just the observed k when it is disclosed. The latter uses linked information. Subtract D's bounds from the total signed change in reverse order to obtain E's bounds. For group releases repeat on each receipt pair and add the limits. There are no other matching constraints.

## Distance in recorded grades

With the two pooled histograms and no linkage, the absolute guarantee is also the smallest number of individual binary grades that must flip to remove the strict direction. Keep U and V fixed at their initial widths. One grade changes at most one of the two quantities in the margin, by at most one unit. While the margin remains positive, U still has more gains. For equality, neutralize that many exclusive gains at U by changing their successful isolated arms from one to zero. This leaves gain counts unchanged. If no direction is required, the distance is zero even when exact equality of E to zero is unattainable.

For the numerical sensitivity first allow any tied or capped call to take either grade for free. Each flag belongs to one recorded arm at one width. Keep unflagged grades fixed initially. Choose the grades in the endpoint recordings before discarding the pairing. The feasible gain counts at each width form an integer interval because a request can be an impossible, optional or certain gain. If the intervals intersect, choose equal counts. Otherwise U is fixed. Compare its minimum signed count and its negated maximum signed count separately to V's maximum gain count. Each comparison uses distinct endpoints, so its adverse values are achievable together. A positive margin is the guaranteed signed amount in that direction after all releases, reversed for U low. At a minimizing release the successful isolated arms needed to erase the remaining margin cannot be free, since changing one for free would improve the adverse objective. The residual distance is therefore sharp as well.

Distances count individual grades across the two four-arm tables. Several edits can concern the same question. They describe how many edits erase a guarantee under these disclosures. They do not imply those edited outputs can be generated by any model. No part of this calculation changes a ranking, a prediction or a measured accuracy.
