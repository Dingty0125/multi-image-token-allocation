# Which errors did a replacement fix?

Start with the [eleven measured suffix settings](SUFFIX_MENU.md). In this follow-up the weights are unchanged. The calibration group, Familiar, chooses 288 both by the number of correct answers and by corrections kept. Call this reading Keep. Any gets credit when any of the eleven answers is correct. It requires a reference for each request. Both use an equal initial allocation of positions. Reading 101 instead uses the same sites as the ordinary allocator 111. It balances nominal image weights only during the visual prefix.

From this directory run the following with Python 3.11 or 3.12. The code needs only the standard library and reads local anonymous grades.

~~~sh
python -BS prefix_menu.py
python -BS -m analysis.baseline_errors
python -BS -m unittest discover -s tests -p 'test_baseline_errors.py'
~~~

The second command prints the full record as JSON. In each panel the six counts under `hits` use these keys.

| Key | What is counted |
|---|---|
| all | All requests |
| gain | B fails and 111 succeeds, shown as Kept |
| both_wrong | Both B and 111 fail, shown as Else |
| errors | All failures of B, shown as Fixed |
| correct | B already succeeds |
| lost | Successes of B that the reading misses |

B is 000, the equal split with unit coefficients. For each candidate calculate Fixed = Kept + Else. The difference between its overall hit count and B's equals Fixed minus Lost. These identities require linked answers. In particular, a reader can miss more of 111's corrections while fixing more errors overall.

## Results outside calibration

Count each of 3,132 requests once, on 557 pairs with disjoint calibration and evaluation images. Previous experiments used the same evaluation images. The baseline gets 1,919 right. The remaining 1,213 requests include 391 gains of 111 and 822 where both fail. The two counts of corrections and their sum give the following comparison.

| Rule | Hits | Kept | Else | Fixed | Lost |
|---|---:|---:|---:|---:|---:|
| 001 | 2,275 | 263 | 187 | 450 | 94 |
| Keep | 2,403 | 295 | 316 | 611 | 127 |
| 101 | 2,389 | 353 | 230 | 583 | 113 |
| Any | 2,623 | 315 | 389 | 704 | 0 |

The results under `contrasts` subtract 101. A win or a loss means only one succeeds on the indicated subset. On all baseline errors Keep gains 117 and loses 89, a net of 28. Any gains 191 and loses 70, a net of 121. Counting only 111's corrections instead gives −58 and −38. This is a retrospective comparison. Only the original eight contrasts in the [weight study](SUFFIX_MENU.md) have its simultaneous bands.

If a correction of 111 has value w and fixing another B error has value one, the observed differences are 86 − 58w for Keep and 159 − 38w for Any. The break-even values are 43/29 and 159/38. This score ignores requests already answered correctly by B. Giving all successes on such requests unit value would change it. The weights in this paragraph value outcomes. They do not enter model inference.

## What value on the allocator's corrections changes the decision?

Include all 3,132 evaluation requests. A success earns one point, increased to w on gains, for w at least one. The score uses the original reference 111. The earlier errors-only score counts nothing on the 1,919 successes of B. Run the following from this directory to reproduce the all-request comparison or vary the value.

~~~sh
python -BS -m analysis.gain_value
python -BS -m analysis.gain_value --weight 53/21
python -BS -m unittest discover -s tests -p 'test_gain_value.py'
~~~

The evaluation coefficients give the net on all requests followed by the net on gains. Observed Keep minus 101 equals 14 − 58(w − 1). It is zero at 36/29. At w = 3 the net is −102 with sharp regrading range [−192, −20]. The upper endpoint is 64 − 42(w − 1), which becomes negative above 53/21. At equality an allowed grading gives a tie. These are fixed-record statements with calibration held fixed. The weight at which a decision changes has no sampling guarantee.

To see why the two lower endpoints can be used together, consider all feasible pairs (d, g) on one request. Here d is the success difference and g indicates a gain. Minimize d, then minimize gd among the minimizers. A larger binary success difference cannot yield a smaller product. Indeed, the possible products at d = −1, 0 and 1 lie in {−1, 0}, {0} and {0, 1} respectively. This gives at least one common minimizer. Negate d for the maxima. Sum the minima or maxima because the allowed assignments are independent across requests. This argument does not extend to adding ranges for two disjoint subsets or to arbitrary fractional grades.

The `support` field counts the number of requests by the number of distinct feasible pairs (d, g), after all marked grades and eligibility have been reconsidered together. The exhaustive test checks all 63 nonempty subsets of the six possible pairs. Figure 1 shows the endpoints before any premium on gains.

## Grades and resamples

Use one binary grade per selected call. Free a grade at a tie or a generation cap. Recount all masks in every assignment. A regraded B success removes the request from the baseline errors and also makes Any correct. In every assignment the lead of Any on baseline errors equals its hits minus the hits in the union of B and 101. The sharp range is 76 to 250. For Keep the range is −16 to 68. Each endpoint is a sum of individual extrema and may require a different assignment.

In the additional empirical check each draw resamples 157, 226 and 174 whole pairs with replacement independently within Single, Two cues and U. All comparisons share a draw. Keep calibration fixed. For each of the three strata report the frequency of the observed strict direction, then the frequency with which every allowed assignment preserves that direction. A tie is insufficient. If a pair occurs multiple times, it can use the same minimizing grades on every occurrence. Consequently the sum of the rowwise minima of the signed contributions, with their resampling multiplicities, is attainable for each tested sign. Different signs can have different minimizing assignments.

The three empirical distributions in each scenario use the integer histogram of pair contributions within each panel. For histogram h of n pairs, the generating polynomial for that panel is the nth power of the sum of h(j) times x to the j over j. Multiply the three polynomials and count coefficients at strictly positive exponents after accounting for any shift. The denominator is the product of the three n-to-the-n counts. The two-sign frequency lies between the larger of zero and the sum of the first two frequencies minus one, and their minimum. The lower and upper percentages are rounded outward. Requiring a loss on Kept and a win on Else under every allowed regrading gives 99.98 to 99.99 percent for Keep and 54.56 to 54.57 for Any. These are finite empirical resampling statements. They do not adjust for study selection or describe new images.
