# Comparing recoveries with the changing set of gains

Use the [receipt panel](RECEIPTS.md), [original and repeat measurements](RECOVERY.md) and [membership labels](RESPONSE_TOTALS.md). Run from this code directory.

~~~sh
python -m analysis.recovery_groups
python -m unittest discover -s tests -p test_recovery_groups.py
~~~

B, M, C and O here denote binary grades for balance, nominal weighting, changed site counts and both. Let \(d=M-C\) and \(g=(1-B)O\). Report \(d\) and \(gd\) averaged over **all** 1,488 requests. A value of 0.10 for the latter would mean that there are ten more recoveries by M than by C per hundred requests in this panel. The number does not describe the percentage of gains. Split the second contribution into requests where B matches the other numerical total alone and the remainder. Under string grading, the latter can include formatting errors on the requested amount.

## What changes when the width increases?

Widths share the same eight requests per image pair. For each of the two paths from 96 to 384 sites, record the changes of \(d\) and \(gd\). Record a signed switch on the intersection of gains, equal to one for C alone at low and M alone at high, minus one for the reverse and zero otherwise. This counts requests. Each direct switch contributes twice its sign to the change of the signed count.

Also split the net change in \(gd\) into contributions from three disjoint sets. For gains at both widths the contribution is the high minus low value of \(d\). For new gains it is the high value. For gains only at low it is the negative of the low value. The first set has a four-by-four matrix with the low state in rows and high state in columns, ordered neither, C alone, M alone, both. Compare counts rather than rates on different denominators.

## Pair resampling

For each grade rule use one family of 72 entries. Four signed contributions at each of three endpoints plus three changes for each of two comparisons give 18 per reader and execution. Draw the same 186 image pairs with replacement for the two frozen readers and both executions. Restart PCG64 at 261320 for each grade. Use 100,000 draws. With pair means \(u_i\), the exact bootstrap standard deviation of the mean is \(\sqrt{\sum_i (u_i-\bar u)^2}/186\). Divide each absolute centered bootstrap change by this standard deviation. Use the inverse empirical 95th percentile of the maximum over the nonconstant columns as the common multiplier. The bands describe between-pair variation under the resampling model. The analysis was chosen after the first inspection. The intervals omit that selection effect. The two grade families are separate.

A second diagnostic asks how many complete pairs would have to disappear from this fixed panel to erase or reverse an observed nonzero sign. Multiply pair contributions by that sign. For any fixed number of deletions the sum decreases most by removing the largest transformed contributions. Stop before the last pair. Missing values mean the original value is zero or the specified result is impossible on a remaining nonempty set. This deletion calculation involves no sampling model.
