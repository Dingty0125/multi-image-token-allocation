# A pair of compatible reports

Run `python -m analysis.signed_gain` to check this example with the packaged binary grades and the two alternative tables. The check needs no optimizer. Use the [same four interventions and information sets](REPORTING.md). All scores are counts.

On 7B with 384 positions, parsed amounts and the original execution, M yields 143 more correct answers than C. Restrict attention to the 183 requests on which B fails and O succeeds. Of these requests 47 are successful for M alone and 67 for C alone. In the measured table the difference D is −20. Here is why even all six pooled paired comparisons and the four total scores in each of the 186 receipt pairs cannot tell us the sign of D.

Let the row labels 00, 01, 10 and 11 denote the success indicators B,O in that order. Write M11 for the total number of M successes on row 11, and OM for the number of joint O and M successes. Use the same notation for C. The D of interest is M01−C01. Denote by z, y, w and x the row sizes inside a single group of eight requests. Let m and c count its M and C successes. The released quantities suffice to evaluate the following two bounds.

* Expand −D+OM+BC. The result is M11 plus the C successes outside row 00. It is at most the sum over groups of min(m,x)+min(c,8−z), which equals 790+812. Since OM=843 and BC=704, this gives **D ≥ −55**.
* Expand D+BM−OM−BC+OC. This equals M10−C10. Within row 10 there can be at most min(m,w) M successes and at least max(0,c−8+w) C successes. The sum of these upper differences is 66−0. Since BM=812 and OC=777, this gives **D ≤ 24**.

Both inequalities are tight even when we additionally require MC=688. In each of the two [witnesses](data/switches/signed-gain.json.gz), the sixteen entries in a group use B,O,M,C from high to low bit. Within each group and each row, allocate the indicated numbers of M,C combinations to the actual requests in any order. The checker verifies all four group totals, every B,O row count by group and all six aggregate two-way tables, then recomputes D. The witnesses preserve both complete pairwise disagreement counts and all cluster-resampled arm means under the same draws. They need not preserve a specific prompt's M or C output, the dependence across widths or the values of any internal model activations.

| Gain row | Neither | Only C | Only M | Both | D |
|---|---:|---:|---:|---:|---:|
| First witness | 53 | 77 | 22 | 31 | −55 |
| Observed | 46 | 67 | 47 | 23 | −20 |
| Second witness | 53 | 33 | 57 | 40 | 24 |

These are finite compatible grade tables. The two counterfactual summaries are constructed, never new measurements. Publishing the gain row itself settles the question.
