# Auditing shared decisions with a smaller preview

This is an offline test of two possible workloads, **Agree** and **Differ**, applied to the [same fixed table of answer calls](ARRIVALS.md). It uses the [pairing model](PAIRING.md). The assignment function receives only the index of the slot preferred by the 192-position preview for each question in each display. Image order can affect that choice. No source identifier, reference answer, response, grade or 384-position prediction enters the assignment. The paired source questions were constructed offline using provenance. The scheduling rule itself has no access to that provenance.

The original two-page panel was already studied. The three-page and constructed tests were fixed before their selector and reader results. All three use MP-DocVQA. In the constructed panel the retained single-page reference may omit another plausible answer on the added page.

## Arrival laws

Let n be the number of distinct requests and d the number of displays. Draw one singleton uniformly for odd n, otherwise leave all requests available. The singleton uses its short decision. Each edge has an integer cost equal to the number of displays where the two short decisions differ. Agree uses a uniform perfect matching among those minimizing the total cost on the remaining requests. Differ uses the uniform law over the maximizers. Both displays use the same matching.

[The solver](analysis/proxy_matching.py) branches on the partner of one remaining request. Optimal completion counts add over tied branches because every labeled matching chooses exactly one partner. The empty set has cost zero and one completion. The number of optimal matchings containing a given edge equals the optimal count on the complement of that edge if the combined cost reaches the full optimum. Otherwise it is zero. Divide this number by the optimal count for **that singleton** before averaging over singletons. Pooling completions across singleton choices would change their probabilities. The recursive solver is exponential in the number of requests. The largest gallery here has 17.

Let P be the resulting symmetric matrix of partner probabilities, s = (n mod 2)/n and e(t) the indicator vector for slot t. Its diagonal is zero and each row sums to 1−s. Use a fair supplier conditional on the entire matching. For short choices u and long choices h on each display, the slot distribution of request i is

    q(i) = s e(u_i) + [(1−s)e(h_i) + Σ_j P(i,j)e(h_j)] / 2.

Each request answers its own question. The sum of q over i is s times the short choice histogram plus 1−s times the long choice histogram under **either law**. A score equal to an additive request effect and a display-specific slot effect has zero gap. A nonzero gap requires that the value of a slot vary across recipients. It need not favor Agree.

## Scope, diagnostics and costs

[The evaluation](analysis/proxy_stress.py) constructs the two laws before reading the long choices and grades into the calculation. Per-case hashes bind the short matrix and the exact counts. Structural movement means that at least one singleton allows more than one total cost. This implies different partner matrices since the two expected costs differ. Conversely constant cost gives identical uniform laws. Credited-slot movement means the q vectors differ for a request in some display. The absolute score gap is at most the average total variation of the q vectors across requests and displays. This bound is sharp over arbitrary grades between zero and one. It is at most (1−s)/2 times the mean row total variation between partner matrices normalized by 1−s. Compute these bounds before averaging over cases.

The long-slot disagreement rate is the probability that an endpoint and its matched partner have different long slots, conditional on being paired. The analogous short rate describes the optimized quantity. Rates are reported with both case mass and paired mass. In a four-question constructed case compute the probabilities p of H, M1 and M2 using the first recipient's possible partners. Identify the source labels only after scheduling. For Δp = p_Agree − p_Differ and M = (M1+M2)/2, confirm

    Agree − Differ = Δp_H (H−M) + (Δp_M1−Δp_M2)(M1−M2)/2.

These are signed contributions of a shift in source alignment and a change within the two mixed matchings. The contrast can reproduce earlier laws on some units. Shuffling only the proxy columns uniformly together across displays, while retaining actual singleton decisions, gives the uniform matching in expectation by symmetry.

A pair uses one long preview (384 positions) and two independent answers (384 each). The singleton uses 192 + 384. Both workloads and the Short, Balanced and Widen references charge 576n visual appearances per display. Building the workload uses n short decisions per display. An evaluator already running Short can reuse its decisions. With this construction charged, including reuse of the singleton decision, a scheduled workload costs 768n − 192(n mod 2). Without reuse it costs 768n. Both displays must be available in a coupled construction. The raw bill counts all displays. Its weighted counterpart is per eligible request under the study's weighting. One selector call has one row per page. Runtime, generated lengths, text and feature costs can differ. The test does not prescribe how to pair queries in production.

The paired inputs have an extra numerical restriction. Each 3B score vector must reverse exactly when the two pages swap order. With ties resolved in favor of the first slot, a request's short choices across displays can be (0,1), (1,0) or (0,0). The last case is a tie. Choices (1,1) cannot occur. Of the 81 four-request arrays allowed by this restriction, 39 make every matching optimal in both directions and 42 select one matching for Agree and both others for Differ. These are counts of possible arrays, separate from empirical rates.

To see why, a single binary display can prefer one matching only in a 2–2 split. Other splits give identical costs to all three matchings. If both displays have 2–2 splits, their positive indices are disjoint, since (1,1) is impossible. They must be complements, so they prefer the same matching. A single 2–2 split fixes the preference when the other has none. The general solver also handles two discordant 2–2 splits. Its 256-case unit test covers the broader binary domain.

Consequently the constructed data satisfy 3 Uniform = Agree + 2 Differ for each gallery and after averaging. On this panel the two differences to Uniform are scaled copies of a single contrast.

## Uncertainty

Use the same distinct-input, candidate and annotation rules as the [arrival study](ARRIVALS.md). Every original gallery with n ≥ 2 contributes n/N to the denominator, N being the total number of distinct inputs in its connected component. Weight its mean score by the same quantity. Each constructed unit averages both displays and has total mass one. For each reader and menu the tests compare Agree to Differ and each to Short, Balanced and Widen. The simultaneous family contains 42 columns per panel per grade convention. Resample the 173, 80 or 119 original units 10,000 times with replacement. Use seeds 261286, 261287 and 261288 for double, triple and window. Default ANLS is primary. Use the 95th percentile of the maximum absolute standardized deviation. Columns with bootstrap standard deviation no greater than 1e−12 receive no direction.

Declare a reversal only when the Agree minus Differ gap and the two gaps to the **same** comparator in the same cell have simultaneous limits strictly in the three required directions. The reverse rule is symmetric. Grade sensitivities free tied or capped answers after subtracting all shared call coefficients. These give sample ranges, separate from the resampled limits. Uniform, hindsight extrema, assignment frequencies and the two signed source contributions are descriptive.

## Rebuild

Use the graded inputs from the [arrival runs](ARRIVALS.md). No additional decoding is required. From this directory run the commands with fresh output names and Python assertions enabled.

~~~sh
python -m unittest discover -s tests -p 'test_proxy_matching.py'
python -m analysis.proxy_stress double --out stress-two.json
python -m analysis.proxy_stress triple --out stress-three.json
python -m analysis.proxy_stress window --out stress-constructed.json
~~~

Add `--data work/graded` when using new inputs. The field `work` contains case counts, costs of optimal pairings, the two TV bounds and the links to the law digests. The field `charges` separates policy and setup bills. The field `panels` includes levels, all 42 contrasts, paired unit numerators, denominator weights, limits and sensitivity bounds under each scoring convention. Multiply grades by 100 for points.

