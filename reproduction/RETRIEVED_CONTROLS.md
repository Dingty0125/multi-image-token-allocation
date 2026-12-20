# Overall versus recovered credit after page retrieval

From the reproduction directory, with Python and NumPy, run

```sh
python -m analysis.retrieved_controls
python -m unittest discover -s tests -p test_retrieved_controls.py
```

The [original measured actions](FETCH.md) already contain the four readings in the paper's opening design. We inspected these results before defining this secondary comparison. Its nominal intervals describe sampling variation under the stated assumptions. They leave selection unadjusted. The original family of twelve comparisons stays separate.

## Four readings on the same document question

Use each existing grade after averaging all target records for that input and action. The predicted winner stays the same in all four actions. The second page is its runner-up and the reader sees both in physical order.

| Action | Winner and other counts | Assigned sums | Additional vectors |
|---|---|---|---:|
| B, U8 | 192 and 192 | 192 and 192 | 0 |
| M, U14 | 192 and 192 | 336 and 48 | 0 |
| C, V8 | 336 and 48 | 192 and 192 | 144 |
| O, V14 | 336 and 48 | 336 and 48 | 144 |

Each action uses the same page scan and a fresh 384-site read. C and O require more winner features. No page annotation controls this allocation.

For scores b,m,c,o in [0,1], let d=m−c. At a threshold t, a gain requires b<t≤o. Count M alone as +1, C alone as −1 and the other outcomes as zero. The integral h of that count over all thresholds is the positive part of min(m,o)−b minus the positive part of min(c,o)−b. In particular h is between zero and d, in either order, on every input. The weighted mean can still have a different sign. Both means use all input weights. Outside is the remainder d−h, including thresholds with unchanged B and O outcomes.

## Interpreting the output

Multiply credit units by 100 to obtain points. The two original sets of groups, wider grouping, weights, grade rules and filters follow [the reader protocol](FETCH.md). Study ANLS uses the stated string convention including list answers. Output for the alternative scoring rules and the nine subset checks is descriptive.

For each grouping, start a PCG64 generator at 261396, draw 100,000 samples of complete clusters with replacement per panel in the order MP then external, and reuse the same multiplicities for all four actions. Keep the original input weights through grouping and renormalize each draw. Resample inactive groups as well. A zero-mass draw or constant contrast aborts this calculation. Neither occurred. Divide the centered deviations by the sample standard deviation of the corresponding bootstrap estimates. Use the 95,000th smallest maximum absolute standardized deviation across the four contrasts as the multiplier for two-sided limits. A limit within 1e−10 points of zero cannot resolve a sign.

For fixed inputs free every call with a cap or a tie at the specified steps. The overall difference takes its minimum with m at its lower endpoint and c at its upper endpoint. This also minimizes h at fixed b and o. With m and c held fixed, h is a signed interval overlap. Try the widest and narrowest possible gain intervals including empty ones. Exchange the m and c endpoints to maximize. Each range separately uses the same credit for each occurrence of a call. The grade ranges do not account for changes in unflagged outputs or sampling uncertainty.

On the external panel M leads by 2.08 points in mean score and trails by 3.22 points on gains. The nominal limits for the score lead cross zero. Both observed signs can reverse under first-step tie or cap regrading. On MP the corresponding differences are −3.63 and −6.67 points. The MP gain difference stays negative under the wider flag rule. Treat these as comparisons of the four specified readings, with no claim about the cause of a correct answer or a superior deployment policy.
