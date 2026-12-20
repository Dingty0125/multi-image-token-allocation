# When nine choices miss a successful allocation

Run these commands from the code root. The first two read recorded grades with the Python standard library. The tests also need NumPy. Use the analysis environment described in the [README](README.md) for the test command. See the [measurement protocol](DENSE_CASE.md) and [old comparison](MATCHED_CONTROLS.md) for the selection criteria and the exact image and weight settings.

```sh
python -m analysis.dense_case
python -m analysis.dense_agreement
python -m unittest discover -s tests -p 'test_dense*.py'
```

A single 3B question was chosen using the earlier answers. Both new executions reproduce the same response identities at the 7-to-1 settings. At 96 sites moving sites with balanced sums recovers the answer. At 384 sites the weight-only change succeeds instead. The strongest earlier control allowed the other intervention any of nine fractions. It still failed. Does this observation survive a denser grid?

## Positive allocations

The model favors one receipt. M changes its assigned sum to s out of 384 on balanced sites. C gives it r sites, keeping the assigned sums equal. The other receipt keeps the remainder. Here each receipt has positive count and weight. For the site path, r is the real count. All ranges below include both endpoints and proceed one integer at a time. A correct amount can have different formatting.

| K | Path | Choices | Correct amount in singletons | Correct amount in batches of nine | Correct in both with all ties and caps counted as failures |
|---|---|---:|---|---|---|
| 96 | M | 383 | none | none | none |
| 96 | C | 95 | 83–95 | 83–95 | 83–84, 86–92, 94 |
| 384 | M | 383 | 258–383 | 257–383 | 258–383 |
| 384 | C | 383 | 371–383 | 371–383 | 371–383 |

At K = 384 the earlier maximum was 360 sites. All thirteen successes on C are clear in both executions, including under the string grade. An exclusively weight-based interpretation at that width fails. These thirteen cases test thirteen settings of a single question. They are not thirteen independent questions.

At K = 96 the weight-only path has three flagged positive sums in singleton execution (378, 379, 380) and two in nine-row execution (382, 383). In either execution a flagged grade could change the statement of absence. A separate retrospective check asks whether the **same** sum could succeed in both. There is no such positive integer sum under this flag model. If either sum may be zero, the assessment changes. Both layouts flag s = 384.

## Reading the results

The original finite comparison tests for success on M at 96 or C at 384. The success of C at 384 refutes joint absence at once. The two layouts disagree on one grade vector at each width. At 96 one formatted answer differs under the string rule. At 384 M at s = 257 gives a different parsed result. Neither disagreement affects the thirteen successes. The two joint directions and all string and amount scores remain in the first command's output.

For the second command let H denote observed successes and F flagged coordinates of a path within a layout. Changing flagged labels can never remove an element of H outside F or introduce a success outside the union. Intersect the two lower sets or the two upper sets to obtain the sharp extremes of common success. Setting all flagged outcomes to failure or to success attains each limit. This check covers the recorded ties and caps only. The program expresses each fraction by its numerator over 384. On C at K = 96 divide reported numerators by four for the site counts above. Settings between these coordinates, different orders, other readers and unrestricted numerical changes are outside the comparison.
