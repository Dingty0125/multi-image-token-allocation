# What do the final links reveal?

Run from the reproduction directory with Python and NumPy.

```sh
python -m analysis.rematching
python -m unittest discover -s tests -p test_rematching.py
```

This retrospective check starts with the two endpoints of every [binary width comparison](WIDTH_LINKS.md), including both [additional receipt layouts](MATCHED_CONTROLS.md). It retains preview errors. Read `score` for the default grade and `exact` for literal grading. The keys starting with `kh`, `kc`, `rk` and `sky` identify photos, test receipts, additional receipts and the repeat of the last panel. The digit denotes reader size. Fixed and native refer to total assigned weight. These 32 summaries overlap. A sign count across them has no sampling interpretation.

## Three uses of matching

A gain requires B to fail and O to pass. On gains at both widths, record the four states neither, C alone, M alone, both. The `matrix` field uses this order at low width down the rows and high width across the columns. A forward switch goes from C alone to M alone. The reverse goes the other way. Let k be the number of common gains in a block, x count low C alone, and y count high M alone.

* **Incidence.** The matched cell counts requests with both labels. Its sharp interval without residual links is [max(0,x+y−k), min(x,y)]. The remaining width of the interval is min(x,y,k−x,k−y). Sum endpoints over pairs. A block has a fixed count when this width vanishes. Its count can be fixed even when the identities are unknown.
* **Signed contribution.** Direct switches contribute twice forward minus twice reverse to the signed change on common gains. The [joint bounds](WIDTH_LINKS.md) respect the competing labels. The change itself is fixed by the two state margins. The ratio of the direct contribution to that change is undefined for zero change, and other movements can offset the direct contribution.
* **Association.** Every high label has x/k chances to coincide with a low label under uniform rematching of labeled records. This gives a mean count xy/k. Use the total common set (`pooled`) or keep each pair separate (`within`). Set a zero-size block's contribution to zero. These are finite references conditional on different information. They are independent of any claim about whether reordering questions could be a physical model execution.

`full_rematching` also lets gain membership move at the high width. Its populations include all requests. It has the same two references with the full block sizes and the two labels each including the gain condition at their own width. It answers a different question from rematching on common gains.

## How to read the differences

Subtract each reference from the observation. The within-pair mean minus the pooled mean equals the number of common gains times the covariance of pair-specific x/k and y/k, with weights proportional to k. This is the between-pair term. Adding it to the within-pair residual gives the pooled residual.

The gap in high success rates is the rate on the low C-alone group minus the rate on all other common gains. It is undefined if either denominator is empty. For a full common set of size K with X low labels, its product with X(K−X)/K equals the pooled residual in counts. The high outcomes M alone and both partition any M success. Their gaps and residuals add. Their separate bounds need not add.

In the 3B original fixed example the observed forward count is 55. Uniformly rematching all requests within pairs gives 48.125. If we keep the common gains and their margins per pair, the mean is 859/15. The latter comparison has a lower bound of 53 and an upper bound of 61 for the net count. Reverse switches are then impossible. Fifty forward switches lie in blocks whose forward count is fixed. The 149 common gains have a fixed signed change of 183 units. Direct switches can contribute 106–122 units. Their actual contribution of 110 gives an accounting of these measured answers. It does not establish that a question answered by C alone at low width preferentially switches to M alone.

The output uses exact rational strings for expectations, rate gaps, shares and residuals. Counts are integers. Undefined fields are null. A pooled rate gap can have a different sign from the within-pair residual.
