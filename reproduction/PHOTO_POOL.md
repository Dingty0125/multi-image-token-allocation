# When the recovery and overall rankings differ

From the reproduction directory with the analysis environment active, run

```sh
python -B -m analysis.photo_pool
python -B -m unittest discover -s tests -p test_photo_pool.py
```

The program uses the compressed example files for [paired photos](PHOTO_MATCH.md), [two cues](FACTOR.md) and [one word](HINT.md). It uses the original 7B saliency readings at 288 sites, with both starts in one 18-row batch. Keep U alone from the four versions of the last panel. There is one original instruction for each of 4,220 requests on 693 photo pairs, including all 166 preview errors. Do not mix in separate 9-row readings, 22-row masks, other prompts or a second copy of a measured layout. The new calculation is retrospective, after seeing the signs in the separate experiments. The original planned comparisons and families are unchanged.

## Recover the counts

All positions below are zero-based. Under the first predicted slot, take columns 4, 8, 7 and 14. Under the second take 4, 0, 1 and 12. This selects B (000), O (111), K (100, counts alone) and S (001, suffix weights alone). K and S here count successes. K in the main paper also denotes a site budget. The predicted slot comes from the cue polarity and the two preview scores, with the first slot breaking ties. The annotation scores preview errors. It never substitutes for the chosen slot. Compare the selected grades and any-step ties or caps across the two block orders. Only one outcome per request is used. Score copies of a common anchor together. Each other selected arm is a separate call.

In `panels` and `joint`, the four entries of each `cells` array count (K,S) in ascending binary order. The second minus the third is the net. On the 522 gains B=0,O=1 the two have 48 shared failures, 65 for S only, 113 for K only and 296 shared successes. Use the full denominator to express additive contributions in points. Under `joint.requests` each request has weight one. Under `joint.pairs` double each request in Single and U so every pair has total weight eight. The last row of the paper table is in these units. The denominator of 5,544 counts weighted units, not additional examples. `exclusions` drops each whole panel in turn.

## Check both signs

For each term and request free every grade with any active top tie or no stop in 24 decisions. Enumerate the completions and recompute eligibility. Sum per-request low, recorded and high contributions within a pair. For a fixed resample, repeated pairs must share their grades. Multiplicities are nonnegative so repeating the extremes for the original pair is valid. Test strict S>K on all and S<K on gains on the same draw. Use low on all and high on gains to require these signs for every completion. A violating completion can differ between events.

Resample independently within each panel, with replacement and the original number of pairs. Let P_i encode the multiplicities of the scaled pair contributions after subtracting their minimum. The unnormalized count polynomial is D = product of P_i raised to n_i. The coefficient recurrence uses A D' = B D with A the product of the P_i and B the sum over i of n_i P_i' times the product of the other factors. After the initial constant coefficient, divide at degree j by j times A(0). Restore the sum of n_i times the minima. Check the total count, mean and variance against the histograms. Every integer is exact.

The radius is the smallest integer r with at least 95% of mass at absolute deviation at most r from the recorded sum for that term. For adverse variants center each on its own sum. Given the two favorable marginal masses a,b and total N, the favorable joint mass is at least max(0,a+b−N) and at most min(a,b). The last two columns in the table give the lower bounds as rounded percentages, first with recorded grades and then requiring both signs under every allowed regrading. On the request mix the former probability is between 99.84% and 99.85%, the latter between 66.55% and 66.56%. These are attributes of an empirical distribution. They do not provide a selection-adjusted interval or a probability of replication in other tasks.

## Count replacement losses

`replacement.by_anchor` within each named panel or the combined request mix is a 4 by 4 table with rows (B,O) and columns (K,S). Both are in ascending binary order. For a replacement Z, count additions where O misses, and split O's successes that Z loses by whether B already succeeded. The difference 001 minus 100 on the double misses of B and O is +211, with marked limits +145 to +261. The rest contributes +11 with limits −43 to +73. Limits on different terms need not occur together.

For an illustration give a correct answer on a gain a weight c of at least one. Give other correct answers weight one. Then the difference from keeping O is the raw net minus (c−1) times missed gains. K is below O throughout on the combined requests, even varying marked grades. S ties O at 1+141/161. The smallest and largest possible crossovers are 1+69/193 and 1+212/144. For the low end choose the lowest feasible S and B and the highest O. This simultaneously minimizes S−O and maximizes (1−B)O(1−S). Reverse all choices for the upper end. The program verifies joint attainability locally. It reports `crossing` only if the raw net and missed gains are strictly positive for every completion. All triples give recorded, low and high, in that order. Changing the value of previous fixes can change the preferred option. The cost is hypothetical. These three policies do not exhaust the alternatives.
