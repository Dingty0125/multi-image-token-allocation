# A sign audit for a fixed evaluation panel

An evaluator has chosen a reader, data, within-image ranks, a direction for each request and two widths. At either width, M puts the preference into the visual coefficients while keeping equal numbers of sites. C allocates extra sites while keeping equal coefficient sums. The audit asks which change answers more questions correctly on the fixed list. It uses **two new grades per request** for an endpoint, given a chosen direction. The stopping target is the sign of M minus C. Recovering the exact average or its magnitude can require more data.

## What is guaranteed?

Fix a finite panel of equally weighted groups. Each group has the same number of requests. Each predeclared column denotes one setting and one width. Fix the outcomes of both interventions for all requests before drawing a random order. This means that an answer for an unobserved request must not depend on when it is measured or which answers have already been seen. Correlation between questions or between readers is allowed. Preserve the actual batch shape, initial state, precision, mask and determinism of the reader. Charge any co-computed branches when measuring cost. Neither the number of audited groups nor a fraction of the table is a latency estimate.

The [standard-library implementation](controls/paired_sign.py) returns positive, negative or zero. The default joint error bound is 5% for **one** draw of a random order across all declared columns. Zero requires a census. An early positive or negative sign applies to this finite panel. It cannot establish a generalization claim. Use the complete-panel uncertainty analysis for the latter.

In Python, pass the callback a group ID and a column label. The callback returns a signed integer, the number correct under M minus the number correct under C. It receives no sampling weight. Preserve all requests in the group, including wrong routes and ties. The example below illustrates the interface on a toy table.

```python
from controls.paired_sign import audit

table = {i: {"low": -2, "high": 1} for i in range(100)}
decisions, log = audit(table, ["low", "high"],
                       lambda i, column: table[i][column], per_group=8)
print(decisions)
```

Keep the first draw and its log. The callback must use the same fixed pair of readings as a full evaluation. Do not repeat the audit until it returns a preferred sign. For the recorded four-setting study, even a partial replay must use `SignAudit(186, per_group=8, columns=8)` for every available column. The generic callback in the toy example instead uses the number of labels passed for a new family. Return Python integers, converting a validated NumPy integer with `int(value)` if needed. For a reproducible order drawn in advance, instantiate one `SignAudit` per column, always specifying the **total** number of columns. Feed each stream an independently randomized ordering of groups, or use the same uniform permutation for all. Skip a column once its decision has been made. An order chosen after seeing the outcomes can invalidate the error bound.

## Justification

Let \(N\) be the number of groups, \(g\) their common size and \(p\) the number of columns. For a single column let \(X_i\in[-1,1]\) be the group's net correct count divided by \(g\). For a proposed sign \(d\in\{-1,+1\}\) test the null \(\sum_i d X_i\le 0\). Take a uniform random permutation independent of all outcomes. With \(R\) groups unseen and \(S\) the sum of the signed scores already observed, the conditional null expectation of the next signed score is at most \(u=-S/R\). This follows by dividing the remaining population total by \(R\).

Start five products at one for each direction. With fixed \(b\in\{1/8,1/4,1/2,3/4,7/8\}\), multiply one product at each observation by

\[
 (1-b) + b\frac{1+dX_i}{1+u}
\]

when \(-1<u<1\), using a factor of one otherwise. The nonnegative factor has conditional expectation at most one under the null. The endpoint convention avoids division by zero. The boundary \(u<-1\) is impossible for a true null on a reachable history. Each product and their equally weighted mean are nonnegative supermartingales starting at one. Thus the probability of crossing \(2p/\alpha\) under the null is at most \(\alpha/(2p)\). Equivalently, stop the product mixture on first crossing or at the census. Its expectation is at most one, and its value on the crossing event is at least the threshold. A union bound over true nulls among the \(2p\) directions proves familywise risk at most \(\alpha\). The same proof works when columns stop at different times on a common random order. One can reason about each column's complete hypothetical stream.

After each update use exact arithmetic to check whether the absolute net count exceeds \(g\) times the number of unobserved groups. If so, the sign is certain even under adversarial completions. At equality the remaining groups can still force a tie. This bound is sharp for a strict-sign certificate if unread scores are unrestricted within the stated range. At census use the exact result. Otherwise accept the first crossing. If opposite directions cross together, disable betting and continue to a deterministic decision. This cannot increase the risk. The reference implementation uses rational numbers throughout.

The method applies the existing bounded-mean betting approach of [Waudby-Smith and Ramdas](https://doi.org/10.1093/jrsssb/qkad009) to a comparison of two visual interventions. See also [sampling without replacement](https://arxiv.org/abs/2006.04347), [RiLACS](https://arxiv.org/abs/2107.11323) and [sequential model evaluation](https://arxiv.org/abs/2607.08522).

## Replaying a saved table

Run from the code root after installing the analysis dependencies. The supplied grade tables include order certificates from [a fresh regrade](rerun/pair_identity.py). Their common cohort digest binds the index and the sorted original pair and image identifiers to all requests. The public files contain only that aggregate digest, a digest of the anonymous order and checksums of each group and table header. A match verifies the local tables against that regrade. Anonymous group numbers alone cannot prove sample identity. To regenerate the certificates, regrade the desired panels first and run `python -m rerun.pair_identity rktrain3 rktrain7 zxtrain3 zxtrains` with the same work directory. Then pass `--graded work/graded` to the replay. The identity step also works on a subset of keys. The explicit two-table example keeps the correction for all eight columns. Omitting `--keys` requires both spatial tables and all four order certificates. The two-table command works without the spatial inputs.

```sh
python -m analysis.sampled_audit --keys rktrain3 rktrain7
python -m analysis.sampled_audit --json
python -m unittest discover -s tests -p test_sampled_audit.py
```

The study uses 186 image pairs with eight requests each, fixed nominal total 384, widths 96 and 384, parsed amounts and the original 3B preview. The four settings are saliency Qwen 3B and 7B, spatial Qwen 3B, and spatial SmolVLM2. All settings use the same group ordering. With eight columns and 5% risk the threshold is 320. The demonstration uses PCG64 seed 261249. Its exact rational decisions are checked against the full floating-point trajectory up to each stop. Another 20,000 permutations from PCG64 seed 261250 summarize variability. The simulation computes log wealth in double precision. If either direction comes within 1e-7 of the log boundary at any step, that column in that permutation is recomputed from the start with exact fractions. This guard includes steps beyond the provisional stop. The exact implementation determines the operational rule.

The joint depth is the larger of the low and high depths. It counts distinct groups read under a shared order. Summed depths count group-width pairs if stopping one width saves work. The deterministic comparator follows the same order and waits for certainty or a census. The reported depth quantiles are inverse empirical CDF quantiles. Replay uses stored responses and estimates potential savings in the number of evaluated groups. It is a retrospective experiment on the saliency records. The rule was fixed before inspecting full spatial outcomes.

