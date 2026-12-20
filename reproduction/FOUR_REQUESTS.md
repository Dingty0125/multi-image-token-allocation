# Measuring pairing sensitivity four requests at a time

How much does changing only the pairing of a fixed set of questions change a reader's mean score? The [attainable range](PAIRING.md) describes extreme combinations. Here the matching is uniform. We can recover its variance from four-request changes. For this audit many possible reader calls cancel before inference. The diagnostic can use an existing table of answers, or its design can price a sample of changes.

## What varies

Fix a gallery of n questions with one slot decision h(i) per question. A request supplying the decision for its pair is chosen fairly, conditional on that entire pairing. Each request gets its own reader prompt. Integration over the supplier coin is performed first. For odd n, choose a singleton uniformly before forming the matching. Let m be n rounded down to an even number, and Y the expected mean grade conditional on the singleton and matching. The unit of the mean is the individual question. For the two display orders of a constructed example, use one common matching and average the two scores before computing variance.

The target is V, the expectation over the singleton of the variance of Y over uniform matchings conditional on that singleton. It excludes variation between different singletons, between supplier orientations and across galleries. In a cohort, average V with the same conditional weights as the [arrival study](ARRIVALS.md). The square root of that average is the root mean square of a within-gallery deviation. It is measured in answer-score units. It is neither the standard error of the cohort mean nor the result of comparing two predetermined policies.

## The calculation

For n ≥ 4 choose four distinct inputs uniformly. There are three partitions into two pairs. Choose two different partitions uniformly. Let δ be the difference in the mean grade of **those four** inputs. Use both supplier orientations with equal weights. Reversing the sign leaves the square unchanged.

    V = K(n) E[δ²],      K(n) = 2m(m−2) / [n²(m−1)].

For n=2 or 3 the contribution is exactly zero. Conditional on the singleton there is a single matching. Four inputs with slot predictions 0,0,1,1 and unit credit only for their own slots give matching scores 1, 0.5, 0.5 and variance 1/18.

**Proof.** The argument adapts the exchangeable matching switch of [Goldstein and Rinott, Sections 2.1–2.2](https://arxiv.org/pdf/math/0511427#page=6) and [Ghosh, equations 26–28](https://arxiv.org/pdf/0905.1150#page=6). We condition on switching two different edges. First hold the singleton fixed. Write p=m/2 and let e(i,j) be the sum of two expected credits as defined in [the matching guide](PAIRING.md). Let S denote the sum over matched edges, T the sum over all unordered edges on m requests. A given edge appears with probability 1/(m−1), so E[S] = T/(m−1).

Choose two matched edges uniformly, then replace them by one of the two alternatives with equal probability. Each transition has the same probability as its reverse, so the new sum S' has the same distribution as S. In the sum over pairs of edges, each matched edge is removed p−1 times. Each absent edge connects two matched edges and appears in exactly one alternative for that pair. Conditional on the starting matching B,

    E[S'−S | B] = [(T−S)/2 − (p−1) S] / choose(p,2)
                = −λ (S−E[S]),     λ = 4(m−1) / [m(m−2)].

Expanding the square and using equal second moments gives E[(S'−S)²] = 2λ Var(S). By permutation symmetry the four endpoints are a uniform four-set and the original and replacement matchings are uniformly distinct. Averaging over a possible singleton makes the four-set uniform on the original n requests. The difference S'−S equals 4δ, up to sign. The conditional variance of the score is Var(S)/n² because the singleton credit is then fixed. Combining the identities proves the formula.

A finite uniform distribution gives every matching positive probability. Thus zero V is equivalent to every four-request change having zero effect, and also to zero width over the [admissible pairing laws](PAIRING.md). A finite sample of zero changes does not by itself show that all changes are zero. The [exact calculation](analysis/four_requests.py) checks the switch result against the second moment from individual and disjoint edge inclusion, using integer-scaled grades. Both endpoint and variance checks are made before rounding the result for presentation.

## What must be evaluated

For each display r, let g(r,i,j) be the credit on input i if slot j is favored. Let B(i) denote i's partner. With d displays and a common pair switch B to B', self credits cancel and

    δ = Σ[r,i] {g(r,i,h(r,B(i))) − g(r,i,h(r,B'(i)))} / (8d).

Only the four recipients enter the sum. A change of supplier that gives the same slot contributes zero. Write a for the number of (display, recipient) entries whose two suppliers select different slots. Each nonzero candidate term costs two reader calls before reuse. There are at most eight calls per display and reader-menu cell. The bound |δ| ≤ a/(8d) is available from decisions alone.

To recover V exactly, consider all possible *other* donors for each recipient. With three or more potential donors, any two occur in a switch on a four-set. If they all predict the same slot, skip that recipient entirely. Otherwise, one read per distinct donor slot suffices. When the usual per-question masked answer is already available, subtract calls that are present. We use the complete actual reader tables to price these counterfactual audits. No wall-clock speedup is assumed.

The controlled two-source display has three possible matchings H, M1 and M2. Let M=(M1+M2)/2. The variance within that particular unit decomposes as

    V = 2(H−M)²/9 + (M1−M2)²/6.

Average these terms separately across units. The first uses the mean of the squared within-unit gaps. Gaps of opposite signs can cancel in the mean H−M while adding to variance. The second term can be positive even when the two source compositions score equally.

## Sampling and work

A switch t has weight w(t) equal to its normalized eligible gallery mass divided by three times the number of four-sets in that gallery. The sum of w over switches may be below one because eligible galleries with fewer than four inputs have zero variance. The cohort target is the sum of x(t) = w(t) K(n) δ(t)². Write b(t)=a(t)/(8d) and u(t)=w(t) K(n) b(t)². For one sampled switch with probability p(t), use x(t)/p(t). This is unbiased if p is positive at every positive u. The four laws below are normalized over available switches.

| Proposal | Weight | Information needed to select a probe |
|---|---|---|
| Uniform | w | Input counts and cohort weights |
| Active | w when u>0 | All long choices on galleries with at least four questions |
| Bound | u | The same choices |
| Cost | u divided by the square root of c | The same choices and the incremental cost per probe |

For c use the number of answer calls per reader and menu, counting each display separately. This is 2a before reusing any calls. With ordinary own-choice answers prepaid, each active recipient still requires at least one additional slot. For uniform sampling, selectors can be evaluated on demand after drawing the four-set. The other proposals pay for screening up front.

Under independently variable bounded grades, the largest possible single sample contribution minimized over p is Σu. Indeed the maximum of u(t)/p(t) is at least its p-weighted mean, and Bound attains equality. Attaining an individual upper limit requires assigning one and zero to opposing calls for that switch. The assignments need not agree across switches. By Cauchy–Schwarz, (Σpc)(Σu²/p) ≥ (Σu√c)², with equality for Cost. Thus Cost minimizes one upper bound on the product of expected uncached answer calls and the second moment. Neither criterion guarantees the smallest observed MSE. Both are conditional on the selected answer menu and the information available to the audit.

For D independent draws, the variance of the mean is the single-draw variance divided by D. This is MSE for the **variance** estimate. For exact memoization a call with probability q per probe is paid in expectation 1−(1−q)^D times. The [budget program](analysis/switch_budget.py) also matches expected expenditure by randomizing independently between adjacent positive sample counts. A budget lower than one draw has no estimate. At the full exact budget use the exhaustive result. A zero active set certifies zero after screening. The first positive number of draws where the exact method is no more expensive is then one for the fully screened laws.

The audit counts a long selector or an oriented reader call as one unit of 384 visual appearances. A selector is shared by all six reader-menu cells. The costs in `prices.plans` are in these units, except for each detailed `ledger` where visual entries count actual appearances. The `fixed` ledgers cover galleries with at least four distinct inputs. The `eligible` ledgers include the full baseline, the usual answer C and its union with the extra audit work for **all** eligible galleries. Prepaid amounts in the sampling plans refer to C only on n ≥ 4. A plan with C given reports incremental work. Text and generated positions are separate. These audit costs differ from the deployed policy charge of 576n per gallery. Observed time also depends on implementation, batch size and cache capacity.

## Recompute

~~~sh
python -m unittest discover -s tests -p 'test_four_requests.py'
python -m analysis.pairing_probe double --out probes-two.json
python -m analysis.pairing_probe triple --out probes-three.json
python -m analysis.pairing_probe window --out probes-paired.json
~~~

For a rebuilt experiment use the same inputs as [the arrival analysis](ARRIVALS.md) and append `--data work/graded`. Look under `panels.default.score` for each reader-menu cell. The primary finite estimates are `variance` and `rms`. Multiply RMS by 100 to report points. Multiply a variance by 10,000 to use squared points. The fields `moments` and `prepaid` describe the two proposal settings. The per-size section includes zero-width units. The field `chance` is the probability of an observed nonzero local change under Uniform conditional on n ≥ 4.

The minimum and maximum flag sensitivities sum switch-specific lower and upper bounds. They combine shared calls before assigning grades in [0,1] and test whether zero belongs to the resulting interval before squaring. Different switches can require incompatible grades for the same call. Treat the resulting limits as outer bounds on the variance. They do not establish robustness of the policy comparisons or a population confidence interval.
