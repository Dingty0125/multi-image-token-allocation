# Sensitivity of the paired experiment to additional answers

The [four-question experiment](ARRIVALS.md) asks original single-page questions in the presence of a second page. A plausible answer on that page can be missing from the original answer key. We retain the full input set. Each of 476 original requests has a common key for both orders of the same display, across every model, action and method. Two questions with the same words can still be distinct requests. The 119 two-source units remain the independent sampling units assumed in the original calibration.

## Fixed outputs and scores

The original 752 answer strings are all nonblank after normalization. We lowercase and strip outer whitespace. Blank predictions receive zero credit, even in a hypothetical change of key. The default scorer also assigns zero to a prediction of `none`. The literal scorer treats that prediction like ordinary text. The special case concerns the prediction only. For instance, adding `none` can improve the ANLS of `no` to 0.5 in either convention. A normalized match gets exact credit. ANLS uses the maximum of one minus edit distance divided by the longer string length, retaining values at least 0.5. Each threshold is applied to the stored binary64 score.

Keep every emission, including tied choices, decoding ties and terminations at the 32-token limit. For a source request, pool the responses of both page orders and all three readers. Each reader has two 336/48 masks, two 384/0 masks, balanced 384, 576 and 768 masks, and one dense read. Assign one class per distinct normalized response in these 48 calls. The same response receives the same grade in both orders under any given key.

Fix one of the 60 registered contrasts. Let c(i,z) be the difference in probability of response z on request i, averaged over the two orders, including the random supplier within each question pair. Combine every occurrence of z before taking a bound. The coefficients sum to zero per request. Every 8c is integral. The score s(i,z) lies between 0 and h(z), where h is zero for the null predictions of that convention and one otherwise. The empirical contrast is

    D = (1/476) Σ_i Σ_z c(i,z)s(i,z).

The [numerical procedure](analysis/reference_bounds.py) converts nonzero scores in [0.5,1] exactly to integer multiples of 2⁻⁵³. Thus the sign is that of a sum of integer products with common divisor 8 × 2⁵³ × 476. The stored individual grades are the input to this finite calculation. [Validation](analysis/reference_results.py) compares both display values in every unit, every unit mean, all overall gaps and each reversal flag with the original calculations.

## Four thresholds

* **Extend.** Keep each original key and add any number of nonblank answers to at most k keys. Allow every grade to vary independently in [s,h] within a request. Its largest loss in the numerator is the sum of −c(h−s) over negative coefficients. Its largest gain is the sum of c(h−s) over positive coefficients. Exact matching attains both bounds by adding precisely the required strings. The ANLS relaxation covers more cases than real answer lists because one accepted string can raise several scores. For example, adding `bat` to a key containing only `zzz` gives `cat` two-thirds credit as well.
* **One.** Permit one new nonblank answer per changed key from the union of the 48 predictions, including `none` if observed. For each candidate y, use the updated grade min(h, max(s, similarity(z,y))) on every class. Similarity means normalized equality for exact match, or thresholded edit similarity for ANLS. Take extrema over candidates and the original key. This finite, artificial example is attainable. The gap from Extend can reflect coupling, the one-answer limit and the menu restriction.
* **Replace.** Allow grades in [0,h] with a common grade for each response class within the request. Original credit can disappear. This outer bound also covers arbitrary nonblank replacement keys.
* **Delete.** Drop up to 118 entire four-question units. At each deletion count keep the lowest or highest remaining unit contributions and divide by the new denominator. A request cannot be removed by itself under this rule. All partners and their probabilities among the remaining units stay fixed.

For each of the first three rules sort the possible losses and gains separately. The k largest losses give the lower endpoint and the k largest gains give the upper endpoint because changes to different keys are unconstrained. This uses no assumption of statistical independence between questions. Each threshold is the first budget permitting the loss of the original strict point sign, including a tie. A zero threshold denotes an original tie and a null threshold denotes no crossing. For an initially positive ANLS gap, an Extend threshold of k guarantees positivity through k−1 edits. A One crossing at j supplies an attainable example at j edits. Replace crosses no later than Extend, which crosses no later than One.

All four metrics and their 60 columns are reported. The three original simultaneous tests still determine support for any particular reversal H > rival > M. Losing any one of the three point signs breaks that conjunction. Its threshold is the minimum of the three thresholds, equal to the minimum for the two rival margins because H−M is their sum after orienting both positively. The adversary may differ across columns. This calculation does not estimate the number of actually ambiguous inputs, certify the semantics of a candidate, change a sampling decision or handle display-dependent answer keys.

## Reconstruction

From the reconstruction directory with NumPy installed, run

```sh
python -m analysis.reference_results --out sensitivity.json
```

The [anonymous input](analysis/reference_inputs.py) uses the ordinary [arrival records](analysis/arrival_inputs.py) and `data/arrival/responses.json.gz`. Each request adds only the local class numbers and nonzero similarities between distinct classes that can increase a grade in at least one of the two conventions. Equality gives the diagonal. Omitted entries contribute no improvement. The order digest covers the anonymous input table. No predicted or reference strings are included.

For a full regeneration with the original private inputs, first follow the arrival instructions through all three paired readers and the selector. Then run `python -m rerun.references --work work`. The [extraction](rerun/references.py) checks the source keys across readers and orders, and directly regrades every candidate for every distinct response against the updated list. Run the first command again with `--data work/graded` and a new output name. The full report saves envelope values at 0, 1, 5, 24, 48, 96, 238 and 476 affected requests, and 0, 1, 6, 12, 24, 59 and 118 deleted units.
