# Could partial credit explain the majority contrast?

This retrospective check uses the [same three measured readings](SITE_CREDIT.md). Hard moves all positions to the prediction. Starting from O, Z keeps the sites and prefix and changes the two suffix weights. The question is whether Z recovers a majority of **the same** improvements that Hard makes over O. We consider a change in the grading scale or the unit of averaging, with the preview, answers and reference convention held fixed.

From the reproduction directory run

~~~sh
python -B -m analysis.credit_scale
python -B -m unittest discover -s tests -p 'test_credit_scale.py'
~~~

The calculation uses the original anonymous records and NumPy for input checks. It reads no checkpoint. All arithmetic after reconstruction of the grades is rational. The output lists every cut and its three totals, the exact-match row, the original scores, the attainable extrema and a witnessing cut for each endpoint. See `photos`, `hpeval7` and `hpevals` in the output. The paper archive has a copy at `figures/inputs/credit-scale.json`.

## A common change of scale

Write o, z, h for the grades. On each record, count g = max(0, h − o) and r = max(0, min(z,h) − o). Aggregate with the specified positive weights to obtain G and R. Then C = 2R − G is positive exactly when Z keeps more than half of the improvement. The share R/G is undefined if G is zero.

Use any one nondecreasing transformation of the grades with endpoints zero and one fixed. Apply it to all three policies on all records of the panel. At threshold t in (0, 1], replace each grade y by the bit [y ≥ t]. On these bits the contribution to C is (1 − o)h(2z − 1). Distinct positive grades and 1 supply all possible pass patterns. For a general transformation, its successive increases on the sorted levels are nonnegative and sum to one. Each increase contributes only when the relevant interval crosses that level. The transformed C is therefore a convex combination of the threshold values. Either extreme can be attained by choosing just one cut. The identity scale uses the gaps between levels.

The second range also allows tied or capped calls to receive any grade in [0,1]. At each cut enumerate both bits per marked call, sharing a bit in all terms on that record. For an arbitrary assignment, include its new levels in the same argument. Between recorded levels the fixed pass pattern is constant, and either pass bit is attainable by setting a free grade to zero or one. Thus the recorded cuts still suffice. These bounds are exact under independent record changes. They can be outer bounds if a repeated call must be consistent across different references. We also eliminate the six records with repeated inputs. For ties in C use larger G and then lexicographically smaller pass triples on each record. For tied cuts prefer larger total G and then the smaller cut. Endpoints are separate possibilities.

## Reading the results

Photos use the 3,132 requests outside calibration, one count per request. The recorded binary grades give G = 389, R = 328 and C = 267 on every scale. Freeing the marked calls gives 220 through 308 for C.

For documents, use all 834 records or the 828 with no repeated input. In each case compare equal votes per record with equal votes per connected component after averaging its retained records. All 173 components remain. JSON stores every document result in points out of 100. In the paper's exact-match columns alone, rows labeled Record convert G, R and C to counts by multiplying by the number of records and dividing by 100. Group rows keep points throughout. Each t is a threshold on the original grades.

* On recorded grades, C stays strictly negative for both readers in every document setting. The highest values are about −3.118 points for 7B and −0.120 for Smol. At exact match with equal record votes, Z keeps 6 of 48 improvements for 7B and 1 of 3 for Smol under either inclusion rule.
* With grade flags freed, 7B retains the negative sign at exact match under equal record votes, with a range of −69 to −6 votes. It also retains the sign at every scale under equal component votes. The upper endpoint on all records is about −0.156 points.
* Combining equal record votes, grading uncertainty and a common cut of 1/2 admits the opposite sign on 7B. One witness keeps 28 of 53 wins, giving C = +3 votes, even after excluding repeated inputs. Smol admits positive values under all four averaging and inclusion choices when flags and scales can change.

These are finite sensitivity results for these readings. The extrema are not sampling intervals. The calculation adds no tests to the original nine terms. It leaves differences in construction, labels, reader behavior, resolution and preview accuracy between photographs and documents.
