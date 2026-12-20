# Can paired slot counts explain the change in score?

[The four-request diagnostic](FOUR_REQUESTS.md) measures variation as requests change partners. This calculation asks what can still change if we keep the counts of paired selector decisions fixed. It uses the same answer table. All results are descriptive, conditional on the questions, displays, scores and matching law.

## A case where counts tell the whole story, and one where they miss it

Every pair has two recipients. A fair coin chooses whose predicted slot both use. Suppose two questions select slot zero and two select slot one. Either no pair mixes decisions or both pairs do. In the latter case every recipient is exposed to the opposite slot with probability one half. The number of mixed pairs determines the expected score exactly, even if credit for seeing the opposite slot differs for every recipient.

Now let three questions select slot zero and one select slot one. Every partition has one mixed pair. In [the second four-question example](PAIRING.md), it matters which of the three gets the partner with the rare choice. All three partitions have the same histogram. Their expected scores are 0.75, 0.8125 and 0.875. The best predictor using the histogram has a root mean squared error of 5.10 points. The variation comes entirely from the identity of partners. These examples use artificial grades.

## Conditioning

For a gallery of n distinct inputs, draw a uniform singleton when n is odd. The singleton uses its own short decision. Fix the singleton and draw a uniform perfect matching on the remaining m inputs. Conditional on this matching, choose the supplier of the long decision in every pair fairly. A score Y integrates over these supplier choices. For the constructed two-source examples use both orders of the images with one matching and average across orders.

The type of a request is its vector of long slot decisions across displays. A natural gallery has one display and each type is just a slot. A constructed example has two orders and uses the **joint** vector. The histogram N counts unordered pairs of types. Let c_ab count requests of type a whose partner has type b. A same-type pair contributes two to its own diagonal. N fixes all c_ab. The predictor observes the full response and decision tables, the singleton and N. It receives no extra information about the realized matching. N can identify particular partners in some cases.

Write V for the expectation over the singleton of the conditional variance of Y. First hold the singleton fixed. The variance of E[Y | N] is the part explained by counts. E[Var(Y | N)] is the variance left within counts. Average each over the singleton and then over eligible galleries as for V. The second term is the minimum mean squared error for predicting Y with the information above. The conditional mean attains it. For any other predictor, expanding the square leaves its squared distance from the conditional mean as an additional term, because the conditional residual has mean zero.

## Exact calculation

In the remaining set A, let a_i be request i's type, s_a its type size, and f_i(b) its average credit across displays on the slots in vector b. Let μ_ab be the mean of f_i(b) over i of type a. Let q be the singleton credit, or zero otherwise. Then

    E[Y | N] = q/n + [Σ_{i in A} f_i(a_i) + Σ_{a,b} c_ab μ_ab] / (2n).

This keeps every own grade. The mean μ_aa is never needed for a partner of type a when s_a=1. Compute the variance of this expression by edge inclusion [as for the full score](analysis/four_requests.py). Define r_ib=f_i(b)−μ_ab for members i of a. For m≥4 the residual variance is

    Σ_{a:s_a≥2} Σ_{b<c} (s_b−2·1{a=b})(s_c−2·1{a=c})
        × Σ_{i of type a} (r_ib−r_ic)² / [4 n²(m−1)(m−3)].

For m<4 the matching is fixed and both terms are zero. All coefficients in the sum are nonnegative. Thus the residual vanishes precisely when each positively weighted difference of credits between two partner types is constant within that recipient type.

To justify this, first allocate partner types to members of each recipient type, conditional on N. Every such allocation has the same number of completions. For distinct types this count uses a bijection of the two corresponding sets of endpoints. Same-type endpoints form an unrestricted matching. The choices multiply and depend only on N. Thus assignments are independent, uniform permutations within each type. This proves the conditional mean formula.

For a type a with s≥2 members, repeat each residual column b exactly c_ab times. The variance of the sum under a random permutation is the squared norm of the doubly centered matrix divided by s−1. This standard permutation formula follows from [Chen and Fang, Eq. (1.2)](https://arxiv.org/pdf/1111.3159#page=2) with fixed entries. The residual columns already sum to zero. Center each row and write its sum of squares in terms of all pairwise differences. This gives the sum, over b<c, of c_ab c_ac times the sum of squared residual differences in that type divided by s(s−1).

Choose two ordered distinct recipients in the type. When they receive different partner types they cannot be paired with each other. Exclude both recipients before choosing their partners. Two specified disjoint edges have probability 1/[(m−1)(m−3)]. This gives the expected product c_ab c_ac as s(s−1) times the two available partner counts divided by (m−1)(m−3). Summing the independent variances, scaling by 1/(2n)², then averaging over any singleton gives the result.

## Which outcomes must an exact audit obtain?

Fix the selector outputs, reader, menu and one grading rule. Consider an oracle that returns just one scalar grade for one display, recipient and favored slot. Give the auditor any prepaid entries in advance. Assume the remaining entries can take at least three values each, independently, and that a query reveals nothing else. The [donor-slot scan](FOUR_REQUESTS.md) uses exactly the necessary set of missing keys for V under these assumptions.

For n≥4, consider a recipient and display where other requests can supply two different slots. Any one such donor slot appears with a nonzero coefficient in a four-request switch using this recipient, the two suppliers and any fourth input. V is a positively weighted sum of squares of linear functions of the grades. Its quadratic coefficient for this key is strictly positive. An algorithm that omits the key cannot distinguish completions that agree on every queried value but yield different V. This works along any adaptive transcript because a strictly convex quadratic cannot take a single value on three distinct inputs. A slot that never changes in a switch cancels exactly.

For binary grades with only own choices prepaid, a worst-case example works for any assignment of those prepaid values. Fill each recipient's other slots with its own grade on each display. V is zero. Flip any required unobserved key and V becomes positive. Individual binary transcripts can be easier. With choices 0,0,0,1, set the opposite-slot grades of the first two recipients to x and one, and all other grades to zero. The three scores are x/8, 1/8 and 0. Both x=0 and x=1 give V=1/288.

The lower bound describes this scalar oracle. Actual inference returns a string that can be graded in several ways, and different keys may have known dependencies. The query count is conditional on known selector decisions. It does not measure runtime.

## Reproduce

~~~sh
python -m unittest discover -s tests -p 'test_choice_counts.py'
python -m analysis.count_projection double --out counts-two.json
python -m analysis.count_projection triple --out counts-three.json
python -m analysis.count_projection window --out counts-pairs.json
~~~

Use the inputs in [the arrival guide](ARRIVALS.md). Rebuilt grades use the additional option `--data work/graded`. In each cell, `count` and `within` are the two variance contributions. Their sum is `total`. The suffix `_rms` denotes a square root after averaging. Multiply it by 100 to report points. The field `fraction` is within divided by total, null at zero. The square roots do not add. The `sizes` table includes eligible groups with fewer than four requests. For natural galleries, `galleries` counts ordered displays. For the constructed sample it counts coupled pairs of displays.

The [calculation](analysis/choice_counts.py) uses exact rational arithmetic on the recorded binary64 grades and checks both terms against a second formula for binary decisions on one display. It explicitly enumerates all matchings for eligible inputs on up to seven requests, checks conditional levels, and recovers the full variance independently before writing any summary.
