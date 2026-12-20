# How much of a change from O to Hard is already present in Z?

The [all-sites study](HARD_ALLOCATION.md) starts from an equal allocation B. Here **O** is the starting baseline. **Hard** supplies the improvements to track, and **Z** is the candidate that keeps the original prefix. All three use one common measured preview, including every error. Reach Hard in two steps.

1. At O's positions and prefix, Z changes the suffix multipliers from unit weights to 8/7 on the predicted image and zero on the partner.
2. Hard then assigns all the positions to the prediction. Recompute the prefix and use unit weights. The set of visual sites and their contextualization also change. Both images still pass through the vision encoder.

Run from the reproduction directory with the analysis environment.

~~~sh
python -B -m analysis.site_credit
python -B -m unittest discover -s tests -p 'test_site_credit.py'
~~~

## Recovering a correction

Let o, z and h be the three grades on one record. For a number x write [x]₊ for its positive part. The improvement made by Hard over O is g = [h − o]₊. The part also supplied by Z is r = [min(z,h) − o]₊. Their difference is the improvement made by Hard beyond both alternatives. This works on graded responses as well as binary successes. Compute the following quantities on each record, then apply the same reporting weights to each column.

| Output | Meaning |
|---|---|
| O, Z, Hard | The three grades |
| G | Gross improvement g |
| R | Recovered improvement r |
| extra | [z − max(h,o)]₊ |
| lost_h, lost_z | [o − h]₊ and [o − z]₊ |
| h_over_z | [h − z]₊ |
| D | Hard − O |
| N | (Z − O) − (Hard − Z) |
| C | 2R − G |

Hard = O + G − lost_h. Z = O + R + extra − lost_z. A larger first step N > 0 has a majority interpretation for net improvement only when D > 0. Positive C means Z preserves over half the gross improvement. Values close to zero can leave these questions open. If the denominator is positive, net_share reports (Z − O) / D, and gross_share reports R / G. Only the second fraction must lie in [0,1]. These are observations on the measured data. No intervals are constructed for the fractions.

## Why this question was asked

Photo summary differences were already known. Hard beat O on 389 requests and Z on 92. For any graded records, G − R ≤ h_over_z, so those two counts already imply an observed photo majority. With the earlier flag counts and resampling summaries even the three strict photo directions could be deduced. The linked analysis gives precise overlap, the signed changes and their ranges. The page comparison was specified before the new page readings on previously studied documents. All nine terms form a distinct exploratory family, including repeated endpoints.

## Paired uncertainty

For photos, give every one of the 3,132 evaluation requests one vote and sum signed contributions within each pair. Resample 157, 226 and 174 complete pairs with replacement in three separate strata. Use the smallest symmetric integer radius reaching 179/180 under each exact empirical distribution. Pairs with no contribution stay in the draw.

For each page reader, average ANLS on all 834 records within each of 173 components, then give components equal weight on a 100-point scale. Paired sampling uses the same 100,000 draws of 173 component indices for all six page contrasts, PCG64 seed 26122053. Rank absolute deviations from each original estimate with an integer common denominator. Use order 99,446, counting from one. These quantiles approximate the empirical resampling target. The union bound targets 95% for the family of nine under resampling. It gives no guarantee over study selection or unseen examples.

Regrade ties and capped outputs independently of resampling. Use one assignment per call throughout each record. On photos try all binary assignments. On pages allow every grade between zero and one, including a free grade equal to a fixed interior grade. For example, with o = 0 and z = 2/3 the maximum of 2r − g occurs at h = 2/3. Within each weak ordering the contrast is affine, and every vertex pins free values to endpoints or fixed grades. Distinct references to the same generation may vary separately, giving outer bounds. Both ranges must lie strictly on the same side of zero for a direction. This comparison does not price a site in isolation or establish equivalence.

## A sufficient test without joint labels

With the paper archive available, run `python -BS -m analysis.site_margins ../figures/inputs/hard-photo.json`. The program uses only aggregate counts and one-dimensional pair histograms from the earlier comparison. For a new binary panel you can import `majority` from `analysis.site_margins`. Each tuple gives the number of pairs, requests per pair and count of Hard wins over O in that stratum. All three arms must use the same requests and routing. The example can be checked without installing any libraries.

~~~python
from analysis.site_margins import majority

result = majority(
    strata=[(157, 4, 76), (226, 8, 210), (174, 4, 103)],
    hard_over_z=92,
    flags=(52, 43, 62),
    denominator=180,
)
print(result["recovered_lower"], result["flag_lower"])
print(result["empirical_majority"], result["flag_majority"])
~~~

A Hard win over O missed by Z must also be a Hard win over Z. Thus 389 − 92 = 297 is a lower bound on the overlap. The signed majority margin starts at least at 205. The flag tuple counts flagged O, Z and Hard calls in that order. Flipping one of these can cost at most 1, 2 and 1 units respectively. At least 5 units remain under every allowed regrading.

For a pair let A be the number of Hard wins over O. Its signed contribution T has absolute value at most A and square at most the pair width times A. Center and sum the corresponding empirical variance and magnitude bounds as in the paper. The code uses a ten-term lower bound on the exponential, so a failed test can be inconclusive. The denominator specifies the reciprocal of the marginal tail budget. This calculation does not recover the linked outcomes or their exact distribution. It cannot replace the paired grade records when the bounds leave the sign open.
