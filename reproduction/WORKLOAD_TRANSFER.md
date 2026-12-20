# Transfer to other compression and cache rules

Replay the [matched workload study](MATCHED_WORKLOADS.md) on the original 119 constructed cases, using the grades in [locations](LOCATIONS.md), [sessions](SESSIONS.md) and [independent prefixes](PAGE_BANK.md). The images and questions are shared across all these checks. The earlier responses fixed the four common workload pairs before inspection of the new panels. No evidence here describes held-out images.

## Two different comparisons

1. Keep the original assignment of probabilities to cases from the six original cells. Apply the two gap witnesses at half prevalence or under discrete choices, and the continuous and discrete examples against Short. Report signed differences and the difference from each comparator in each direction. There is no additional search over assignments for this comparison. Separate page or ranking policies may use different resources. The E policy in the location study compares to equal quotas with fixed or personal ranks. The asymmetric R10 and R11 policies compare to one Short-RI per request. The session comparison uses Wc and Sc. For isolated page prefixes the competitors are own selection A and the joint mask W.
2. Recompute the ranges when the H probability in every stratum is a specified p. The stratum key is the entire binary vector of original long and short choices on both orders. For the session or isolated panel also include the new short or isolated choice. This can create finer strata. A frozen transfer from step 1 continues to balance the old vectors, even when it no longer balances the added choices. Report any such drift. In step 2 sort separately by each panel's own H−M difference for sharp endpoints. Also give the two shared priorities from the original 3B hard allocation and the original long likelihood margin. Only the first sort uses the new grades. Compare to a pooled variant with a single stratum. Report the signed gap at p equal to 0.50, 0.80, 0.90 and 0.95 and all open regions of opposite signs, including any direction reversals.

## Stronger matching for the location panel

With fixed page priorities, the distribution of the favored slot for a particular recipient fixes its expected credit. To check what happens with question-dependent priorities, compare M1 with M2. Each matching pairs a question with one from the other source. Require that questions 0 and 1 share both preview choices and that questions 2 and 3 share both, on **both** orders. These are necessary and sufficient for each recipient to see the same distribution of supplied page decisions in M1 and M2. Ineligible cases mix both matchings equally on both arms. A fair supplier coin still governs each pair.

For each policy take the absolute within-case difference of M1 and M2, averaging over both display orders and coins first. Summing these differences over eligible cases and dividing by 119 gives the largest attainable mean gap for this restricted family. It is an outcome-informed bound. For a fixed priority use the matching with larger 3B R11 score against the other matching. Separately prefer the larger total intersection of the 3B equal-quota RI masks, summed over both edges and orders. The latter score uses additional mask computation. Both comparisons average the two matchings on ties. Report signed differences, their conditional versions on eligible cases and perturbation ranges holding those priority choices fixed. Capped or tied credits vary jointly across all appearances of the same physical call for a given recipient.

Count mask, string and score changes on the partner calls. A changed site means one retained site is replaced. There are 384 retained positions per call. A partner supplies the decision only half the time, so the maximum gap is at most half the mean absolute grade change over partner comparisons. S and R10 must have identically zero gap under the eligibility condition. The same prediction exposure need not determine the physical sites when a ranking is also shared. The larger 3,072-position cost of R01 covers four long selections, unlike the two of R10 and R11. There is no additional simultaneous test.

## Commands

Run the corresponding parent experiment first. These commands use the archived response grades and preserve the previously supplied assignments.

~~~sh
python -m analysis.mix_profiles locations --out locations.json
python -m analysis.identical_choices
python -m analysis.mix_profiles sessions --out sessions.json
python -m analysis.mix_profiles bank --out bank.json
python -m unittest discover -s tests -p test_identical_choices.py
~~~

Each profile file includes group memberships, priority orders, piecewise-linear curves, exact rational knots, signed comparisons at all four rates, effects of the fixed assignments and a digest identifying the original workloads. The diagnostic uses independent counters for the full vector and the fixed membership condition. It never queries a new reader.
