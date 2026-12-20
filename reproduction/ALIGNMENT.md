# Is the change on the same requests identified?

Use the two small tools here with Python 3.11 or 3.12. They require no external packages. See [the four-arm setup](PORTABLE.md) for the intervention, the full linked analysis and task-specific scoring. These tools ask how much remains knowable when the links between two visual budgets are discarded. The signs concern the given grades. They do not assess resampling uncertainty.

## Recorded rows

Start from a CSV with two distinct positive integer widths and already assigned grades in [0,1]. Keep exactly one row per request at each width, with group membership and scoring rule unchanged. Columns B, M, C and O must refer to the same request within a row. B balances retained counts and nominal totals. M changes just the totals on the balanced sites. C changes the sites while keeping equal totals. O changes both. Positive signed units favor M.

Use one of three headers. Group names and keys must be nonempty with no surrounding whitespace. Keys must be unique per group and width. The program compares the same keys at the two widths. A group without keys must still contain the same requests, even though only counts can be checked.

| Header | Links interpreted |
|---|---|
| `group,width,B,M,C,O` | None between widths |
| `group,bo_request,width,B,M,C,O` | B and O grades paired across widths, with M,C exchangeable inside each exact B,O stratum |
| `group,request,width,B,M,C,O` | All grades paired across widths |

For a full input the program reports all three regimes. A file with an unordered row key repeated across widths can create spurious matches. Drop the key when links are unknown. Use the measured four-arm executions for the paper's original tables. Fixed total can require nonunit multipliers in B and O.

```sh
python overlap_audit.py example/recovery.txt --summary
python overlap_audit.py example/overlap.txt --summary
```

Omit `--summary` for exact rational numbers in JSON. Each request has mass inversely proportional to its group size, and each group has equal weight. On one row, a gain at threshold t in (0,1] means B < t ≤ O. Its label is the thresholded M grade minus the thresholded C grade. H averages the label on gains, counting zero elsewhere, over all requests and thresholds. G averages the gain indicator. The change in H equals S + E. S is the change on common gains at the same threshold. E counts entering labels minus departing labels. Both use the entire panel.

Q reports outer bounds using panel G and H at each endpoint. The upper bound on S is min(G_low − H_low, G_high + H_high). Negate the labels for the lower bound. A averages these bounds computed per group. Both always include zero for S. Under U the two unordered tables are known separately in each group. Under P the matched B,O slots are also known. L shows the actual decomposition. U and P have attainable endpoints. No guarantee concerns all intermediate values. A reported open interval decision means that the range touches or crosses zero. A point at zero is marked separately.

## A smaller record for the two signed contributions

To write out a summary for this question, choose U, F or K. F adds one flag per group saying whether any single request has O > B at both budgets. K gives the exact count J of such requests. Computing F or K requires the B and O links at collection time. Keep the grouping, reader, score, schedule and collection metadata with each file. Use a new output path for each comparison.

```sh
python release_bounds.py make example/overlap.txt K > overlap-k.json
python release_bounds.py read overlap-k.json
```

The reader uses only the summary. No names, request IDs or original row order are necessary. Small or distinctive groups can remain identifiable. The release supplies no formal privacy guarantee. It does not record data needed to change the grading rule or to identify individual switches.

For each group retain its size n and two unordered lists. At each budget omit all rows with O ≤ B. On remaining rows clip M and C to [B,O]. This preserves their thresholded values throughout the gain interval. When all remaining grades are binary, store just three integer counts of negative, neutral and positive labels in this order. The two neutral cases can be combined because their label is zero everywhere. The original four-way outcome counts are still useful for other questions.

A possible matched pair has common interval (l,u] with l the larger B and u the smaller O. Put f(z) = max(0,min(z,u) − l). The high contribution f(M) − f(C) less the low contribution gives the integrated edge cost. Match entire rows for all thresholds. A separate permutation at each threshold can give unattainable bounds.

If a and b rows improve, J ranges from max(0,a+b−n) through min(a,b). Any J disjoint edges between improving rows can be completed with non-improving rows. For U take the lowest and highest costs over all such J. For F restrict this to zero or to positive values. For K fix J. For each J use the binary formula in [the membership bounds](GAIN_TURNOVER.md), or a square assignment of order a+b−J. Pad with b−J dummy rows and a−J dummy columns, allowing only real-to-real and real-to-dummy matches in either direction. A penalty greater than twice the order times the largest absolute cost makes a dummy-to-dummy edge suboptimal even after negation. Sum the group limits with the original normalization. Convert [a,b] for S into [ΔH−b,ΔH−a] for E.

P fixes all B,O slots. The candidate values of l and u are then known per slot. Within each equal B,O stratum assign M,C pairs to those slots at one width at a time. Separate minimizers for the two widths can be combined. On binary grades every gain has B=0 and O=1, so P and K give the same limits. For fractional grades J counts simultaneous improvements that may have disjoint threshold intervals.

The programs are designed for small groups. With fractional grades the exact assignment check uses quadratic memory and cubic time in the group size per assignment. F and U in the smaller release can require solving several such problems. The binary branch needs no cost matrix.

## Examples and checks

In `example/overlap.txt`, the low-width labels are positive over (0,1] and negative over (0,0.75]. High-width scores have zero label over (0,0.75] and (0,0.5]. Both possible matches give J=2 and integrated overlap 0.625. S is −0.125 for the recorded pairing and +0.125 if the high rows are exchanged. K leaves both possible. P distinguishes them because the B,O values identify both slots.

A flag can also lose information relative to a count. With n=4, take low gain labels −1 and +1, high gain labels 0 and +1, and two other rows on each side. If J=2 then nS=1. The flag also permits J=1, where nS can be −1. Conclusions about sufficiency of this flag on particular panels are empirical.

To reproduce the original two-reader, four-panel comparison, install the dependencies for the [research analysis](RERUN.md) and run the following in this directory. For fresh measurements, append `--data work/graded` to each analysis command. The first two commands check small instances. The last two print all comparisons as JSON.

```sh
python -m unittest discover -s tests -p test_overlap_audit.py
python -m unittest discover -s tests -p test_release_bounds.py
python -m analysis.alignment
python -m analysis.improvement_count
```

The two analyses retain all recorded selector mistakes. The 16 comparisons per grade reuse inputs, high-width answers and, across grades, generated strings. Each range is sharp under its specified links for one setting at a time, except the two outer tests Q and A. Decimal JSON estimates summarize exact rational comparisons. Do not round values before checking a strict sign.
