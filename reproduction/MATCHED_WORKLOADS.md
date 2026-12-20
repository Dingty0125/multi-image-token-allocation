# Same page predictions, different policy rankings

This replay uses [the four-question displays](ARRIVALS.md). The two original source pages each supply two questions. Each recipient always answers its own question. A supplier is the first question of a pair, drawn with equal probability. Shared pays 384 visual positions for one preview plus 384 to read each question. Short pays 192 and 384 separately for each. Widen draws one question in the pair to receive 768 and the other 384. Balanced uses 576 twice. Each costs 1,152 visual appearances per pair. Their text lengths, mask computation and wall times can differ.

For each of 119 cases let H pair by source and let M average the two partitions with different sources in each pair. Use a common partition for both display orders. Each case is equally weighted. All six cells use the same 3B selector. The reader can be Qwen2.5-VL 3B or 7B, or SmolVLM2 2.2B. The page split can be 336/48 (ratio) or 384/0 (one). All results are for the earlier measured answers and the original reference for the source question. An added page can make another answer valid. The exercises below are retrospective existence and sensitivity calculations. They are separate from the simultaneous intervals on the registered H and M policies.

## Why a hit rate misses something

Suppose a fixed binary quota is the only effect of a supplier on a recipient. For a given question and page order let q be the probability of using the correct source, and d the grade with that source favored minus the grade with the alternative favored. With g the grade for favoring the alternative, the expected grade is g + qd. Consequently two schedules X,Y with the same aggregate hit rate satisfy

    mean score(X) − mean score(Y) = covariance(q_X − q_Y, d).

Expand the two answers and use mean(q_X − q_Y) = 0, with the population normalization for covariance. Identical q for every row would force equal scores. Equality on the average can hide that the errors on one arm cost more credit. This argument needs the grade to depend only on the two possible actions for each fixed row. If a partner also selects a ranking **inside** a page there may be more than two actions, even at fixed quotas.

## Match all the decision patterns

For each of the four question indices keep both the long and short preview choices in both image orders. These 16 binary entries are the signature. The question indices have fixed source membership. Partition the 119 cases into strata with identical signatures. This produces 21 strata. The largest has 67 cases. Keep the same number or expected number of instances of each matching per stratum in both schedules. After multiplying each count by 1/4 for the two fair supplier coins, the complete joint frequencies of signature, partition and supplier identities coincide. They fix the distribution of every diagnostic calculated from those variables and a uniformly selected display and question index. This includes slot accuracy, within-pair agreement and the frequency of same-source pairs. It does not match real-valued log likelihoods, the identity of the case receiving H or response lengths.

The odds of supplying the preview remain one half on each individual question. Counts can be realized as an exact replay with no sampling. Under a deterministic partition, enumerate all four orientations. With a binary choice of H versus M, use all four orientations twice on H, or all four once on each of the two mixed partitions. The original responses are reused throughout. The workload designer has access to the source grouping. The page selector and reader never receive the reference or the source label.

## Curves and crossovers

Set x to the vector of case-specific H probabilities. Give each mixed matching half the remainder in each case. Within a case let D be H minus M. Then the score is mean(M) + mean(xD). The original [mixture](ARRIVALS.md) takes x=p for every case. Here the sum of x in each stratum of size n equals pn. Also consider a single stratum, which fixes the rate alone. Within a stratum sort cases by decreasing D. Assign H probability one to the first floor(pn) cases, the fractional remainder to the next if it exists, and zero to the rest. Moving mass from a smaller D to a larger available D proves this maximum. Ascending order gives the minimum. The two curves are independent of any deployment prior. Within a cell these endpoints are sharp. Simultaneous attainment across cells is a separate question.

The [curve code](analysis/mix_laws.py) integrates slopes using the exact binary representations of measured grades and rational arithmetic. Breakpoints are k/n from every stratum. It locates strict inequalities within each affine segment and joins only intervals sharing a strictly feasible endpoint. The profile output reports open intervals in both directions relative to Short, Widen, balanced 576 and the largest of the three fixed averages. Under an externally fixed priority, early allocates to the largest values first and late to the smallest. Equal priorities use increasing case index. The reference priority uses Qwen 3B hard D. The margin priority uses the average absolute difference of the two long log likelihoods over the four questions in both orders. Neither represents a free schedule available online.

## The same pair of schedules in every cell

The [common comparison](analysis/mix_common.py) maximizes the smallest signed margin. The gap problem uses the six differences between X and Y. The ordering problem uses the twelve differences X minus comparator and comparator minus Y. For a common p, the value of a feasible assignment lower bounds this maximum. For any nonnegative prices summing to one, the price-weighted mean of the differences upper bounds their minimum. Each arm's contribution to that linear mean can be maximized by the same stratum sort. If p is also free, check the union of all breakpoints. The maximum of an affine segment occurs at an endpoint. The files store rational feasible witnesses and prices. Verification checks the actual gap without trusting numerical optimality.

A second family assigns every case to H or M deterministically, matching counts within strata but allowing different rates across strata. These integer witnesses supply attained values only. In particular the continuous common-p optimum does not bound this family. One optimization used a finite node limit. Reproduction evaluates the supplied allocations by rational arithmetic independently of any solver. A fresh numerical proposal can differ.

The primary cases chosen for transfer are the continuous half-rate and binary gap witnesses, and the free-rate and binary Short ordering witnesses. They are fixed by the earlier six cells. When applying them to an additional selector, the variable profile_drift counts strata with a difference in their H mass using the expanded decision vector. The original cross-tabs still match. The field profile_total_variation measures the total variation distance on the expanded signature and matching, equal to the sum of the absolute H mass differences divided by 119. The two opposite mixed differences each account for half that mass. The new cell-specific curves, in contrast, use the expanded signatures when optimizing. Session curves add the cached short selector. Isolated-page curves add the bank choice. [Location](LOCATIONS.md) curves keep the original signatures.

## Checking sensitivity

The [tie analysis](analysis/mix_robust.py) gives separate results when freeing a capped or first-step-tied call and when freeing a capped or any-step-tied call. Fix a question, display and menu. Its difference from Short is the probability of using the other action times the grade difference between the other and the Short action. This probability is nonnegative. The lower difference sets any free other grade to zero and any free Short grade to one. The upper difference reverses these choices. Identical actions cancel automatically. Distinct question-display-action triples vary independently. Test the universal conjunction by requiring every adverse signed margin to be positive. A different completion can violate each separate sign. The uncertainty concerns logged grades, without redecoding after a change to a logit.

The outer bound allows any distributions over H, M1 and M2, subject only to identical matching counts **in expectation** within each stratum. Average the signed margins with rational nonnegative weights summing to one. Add any stratum-matching adjustment to the coefficients of X, subtract the same adjustment from those of Y. Counts cancel. Take the maximum adjusted coefficient on each case independently in each arm, add, then divide by the number of cases. This upper bounds the best minimum signed margin for the two arms. A negative certificate rules out the specified robust ordering in this model. It does not contradict an ordering under recorded grades. The candidate adjustments and weights in the second data file are re-evaluated exactly.

## What one more action reveals

The [movement calculation](analysis/mix_impact.py) separates rows with a gain in source probability from rows with a loss. Their aggregate moved masses agree when mean hit rates agree. Let m be the mean positive movement over all rows. If m is positive, multiply m by the difference between the two movement-weighted means of d to recover the score difference. When m is zero all q values coincide.

Treat a pair of workloads as given and a per-question Short log as available. One more grade, for the opposite slot, is enough on each row with a nonzero difference in q to recover the signed gap exactly. Its coefficient has absolute value equal to the absolute difference in q divided by 952. For both absolute levels use the union of rows on which either law can select the opposite slot. For the full three-matching table take the corresponding union within each case. Each nonzero coefficient forces a measurement for exact recovery if all unknown grades can move independently and the assignments supply no information about those grades. This is a conditional cost of verifying a supplied workload, separate from the search that produced it.

## Reproduce

From this directory install the dependencies in `requirements-analysis.txt`. Use Python assertions and new output names.

~~~sh
python -m unittest discover -s tests -p 'test_mix_laws.py'
python -m analysis.mix_profiles window --out profiles.json
python -m analysis.mix_robust --out matched-ties.json
python -m analysis.mix_impact --out movement.json
~~~

The profile run checks [all frozen workloads](data/matched-workloads.json) against the measured primary grades. The robustness run checks [the sensitivity witnesses](data/matched-ties.json). Scores use the unit scale. In profiles look at matched, pooled, objectives and joint. Samples use 1/2, 4/5, 9/10 and 19/20. In a net array the first entry is the difference, followed by its first-step lower and upper limits and its any-step lower and upper limits. The bounds hold the supplied schedules fixed. All mean values in this analysis refer to default ANLS.

For a new proposal install `requirements-search.txt` and choose fresh paths.

~~~sh
python -m analysis.mix_profiles propose --out alternate.json
python -m analysis.mix_profiles window --workloads alternate.json --out alternate-profiles.json
python -m analysis.mix_robust --propose --out alternate-ties.json
~~~

On rerun data, the input directory must also contain the supplied workloads for frozen replay, or a compatible alternative. Numerical changes in generated grades can invalidate the exact certificates, in which case a fresh proposal on those grades answers a different question. No search for a new proposal changes the historical witnesses.
