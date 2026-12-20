# Which intervention recovered the answer?

A successful comparison with ordinary reallocation does not tell you which individual change worked. Save the four answers on the same request, score them with the same rule, and use the small checker below. The [example](example/recovery.txt) is a synthetic CSV with three requests in two groups.

```sh
python recovery_audit.py example/recovery.txt --summary
python recovery_audit.py example/recovery.txt
```

The first command gives a short table. The second returns JSON with the four outcomes on gains and elsewhere, losses, threshold intervals and transitions. The checker needs Python 3.11 or newer and only the standard library. For the example, request k accounts for half the weight. C alone succeeds at width 96, then M alone at 384. It contributes twice its weight to the signed change. The two other requests make a net contribution of zero. The full-panel change is +1.

## Input

Use the seven CSV columns `group,request,width,B,M,C,O`. Request IDs must be unique over the whole input at each width. The group can be a display pair or a connected set of documents that must stay together. Each group gets the same weight. Within a group each request gets an equal share. The checker accepts one or two distinct positive integer widths. If two are supplied, the same IDs and groups must occur at each width. It sorts widths from smallest to largest. Every grade must be finite and in [0,1]. A missing action is an error.

At each width, use a fixed prediction of the preferred image and the same ranking within images for all four arms. Freeze prompt, decoding settings, global coefficient total and application point. In these experiments B uses balanced counts and sums of key multipliers. M changes only the sums, C only the counts, O both. Write the predicted image's share as 7/8 in a changed coordinate and 1/2 otherwise. The equal per-image sums in C can require unequal per-key multipliers. A gain means B failed and O succeeded. It is a different concept from the net score change O minus B, which subtracts losses. For an individual binary gain there are four possible outcomes.

| M | C | Recovery | Contribution to the signed comparison |
|---|---|---|---:|
| 0 | 0 | Neither isolated action | 0 |
| 0 | 1 | The site change only | −1 |
| 1 | 0 | The weight change only | +1 |
| 1 | 1 | Both isolated actions | 0 |

These are outcomes of the specified actions. A zero for M cannot establish that every other weighting would also fail. See [alternative settings](MATCHED_CONTROLS.md). Use the two input widths for one schedule at a time. The checker does not infer whether the experimental conditions or group labels were correct.

## Full and conditional denominators

At a common threshold t in (0,1], replace every grade x by the indicator x ≥ t. Integrate over t from zero to one. For a request with grades b,m,c,o, the gain mass is g=(o−b)₊. Its signed contribution is

```text
h = (min(m,o) − b)₊ − (min(c,o) − b)₊ .
```

The two lengths count thresholds in (b,o] where M and C pass, respectively. Their intersection cancels. With binary grades this is (1−b)o(m−c). With partial scores it generally differs from applying m−c whenever o>b. The average H of h and the average G of g have the same full-panel denominator. The average M minus C outside gains equals the overall difference minus H. On a loss or a tie, neither success contributes to H.

For two widths, the same request must pass the gain test at the **same threshold** to count as shared. The transition matrix uses the order in the table above. Its rows refer to the smaller width. A direct switch between opposite exclusive wins changes the signed value by two. A switch between an exclusive win and a tie changes it by one. The sum of changes on shared gains, signed contributions entering at the large width and the negative of those leaving at the small width is exactly the change in H. With partial grades the matrix entries are masses. They need not count individual cases.

The ratio R=H/G is a second question. It compares successes per unit of gain mass. Calculate it after applying the panel weights. It is undefined when G is zero. With subscripts 0 and 1 for the two widths,

```text
H₁ − H₀ = (G₁ + G₀)(R₁ − R₀)/2 + (R₁ + R₀)(G₁ − G₀)/2 .
```

This arithmetic identity checks the effect of a shrinking denominator. Only the earlier transition matrix tracks which requests stay in the gain set.

## Which outputs are used?

Run these commands from the package root with the [analysis dependencies](requirements-analysis.txt). The example above requires none of them.

```sh
python -m analysis.portable_panels
python -m analysis.portable_panels --exact
python -m analysis.recovery_across
python -m analysis.recovery_scales
python -m analysis.gain_ratios
python -m unittest discover -s tests -p 'test_recovery*.py'
```

| Width file prefix | Evaluation units | Requests | Default scoring |
|---|---|---:|---|
| kheval | 136 photograph pairs | 1,088 | Normalized designated label |
| kceval | 36 CORD receipt pairs | 288 | Parsed amount |
| kdeval | 173 two-page document components | 834 | Best normalized edit similarity of at least 0.5, otherwise zero |
| rktrain | 186 additional CORD pairs | 1,488 | Parsed amount |

The last digit identifies a 3B or 7B reader. Both use the frozen 3B preview slot. Each computes its own visual priorities. A connected component can have several displays. The 834 two-page records include repeated questions on eligible displays. The two receipt panels come from different partitions. No weights were fitted on either. An alternative grade uses a trimmed case-insensitive string match to the designated label, amount string or any document reference. On documents, an empty prediction or the word `none` after lowercasing and trimming receives zero on both measures, even if a reference says `none`. This follows the pinned evaluator with its default string type. The photograph rule uses a designated normalized label. It does not average over annotators. These constructed photo and receipt requests serve as controlled tests. Their scores do not estimate benchmark leaderboard accuracy.

Write N for original positions **per image**, 384 for photos and receipts, 768 for two-page documents. Widths of N/4, N/2, 3N/4 and N apply to the pair, retaining 12.5%, 25%, 37.5% and 50% of all original positions. At every width K the nominal total is N on the fixed schedule or K on the native schedule. These schedules share the same largest measurement. The latter leaves B and O unweighted. The former also changes their global scaling relative to text at smaller widths. Multipliers start with the question, after constructing the truncated visual prefix.

A separate seven-grid calculation includes a third reader on two-page documents. The 7B photo and original receipt reference grid used a 7B preview. For a matched-width check, first change the reference choice to the width experiment's slot, then compare executions at that choice. The drift table records both components. Separate executions can differ even at identical nominal settings. They are never pooled. For other questions see the [individual scores](RATES.md), [joint outcome tables](REPORTING.md) and [second execution](RECOVERY_GROUPS.md). The [cross-width limits](WIDTH_LINKS.md) give exact ranges for switches if the per-request links are missing.

## Sampling and grading sensitivity

All comparisons here were chosen after seeing related outcomes. Intervals describe nominal variability under exchangeable sampling of whole groups within each of the four data blocks. Each complete group is shared across readers and schedules. A sample uses 100,000 bootstrap draws with PCG64 streams from SeedSequence(261323).spawn(4) in the order in the table. In each family take the 95th percentile, by inverse empirical CDF, of the largest absolute centered deviation scaled by the exact bootstrap SD of each nonconstant group mean. For R use the SD of the paired linearization (hᵢ−R gᵢ)/G at the group level and recompute the ratios on every draw. A zero denominator gives that draw infinite deviation. The signed changes (16), component and endpoint estimates (80), ratio changes (16), and adjacent steps in H (48) form distinct families. Repeat each family separately under the alternate grades. The [receipt-only analysis](RECOVERY_GROUPS.md) uses another family covering both executions. Its intervals can differ.

For the 16 H changes only, the code also gives two-sided sign-flip probabilities. Each draw uses one sign per group across all its conditions. Use 99,999 draws from the corresponding streams seeded with 261324, include the observed result, and apply Holm adjustment. This diagnostic assumes sign symmetry under the null. None of the intervals or adjustments accounts for exploratory selection. The settings share examples, so counting their signs is descriptive.

The rescaling check instead concerns the **fixed table**. A common nondecreasing map fixing zero and one is a mixture of common cutoff indicators on the finite grades. Its weights are consecutive increments at the ordered distinct positive grades, including one. Hence each sharp extreme of the change in H occurs at a single cutoff. Endpoints belong to the interval on their left. The checker uses exact rational group weights for threshold signs. A single cutoff at one should not be confused with a different string normalization.

A sensitivity option allows arbitrary grades for calls that reached the length cap or had a zero first-token margin. First fix the desired direction of the signed difference. To maximize h, raise any free m to one, lower any free c to zero, then expand (b,o] if m≥c and contract it otherwise. Only free endpoints can be moved. To minimize h, exchange m and c. These assignments are optimal at every cutoff simultaneously. Opposite choices at the two widths therefore attain the adverse change, including any changes in gain membership. No claim is made about unrecorded later ties, alternate annotations or rerunning a decoder.

For the normalized difference R₁−R₀, positivity under monotone maps requires more care. When both gain masses are positive at every cutoff, compare H₁G₀ and H₀G₁. The difference is a quadratic in the mixture weights. The program checks the symmetrized coefficients with integers after clearing common denominators. Strict positivity of all coefficients suffices. A nonpositive diagonal gives a single-cutoff counterexample. Other cases can remain unresolved. This check keeps all grades fixed before rescaling. The returned extrema for R cover single cutoffs only.
