# Test a new allocation rule

A higher score after moving visual positions toward one image can come from two changes. The set of retained sites differs. Giving a source more keys also gives it more terms in the attention denominator. Two extra readings distinguish the effects of the chosen controls. The protocol works with any fixed selector and ranking. A selector may depend on the question. Count any extra model calls used to obtain it.

## Make the four readings

Suppose the reference mask keeps 4 keys from each image. A candidate keeps 7 from the first and 1 from the second. Both use the same per-image priority lists. Gather indices in original sequence order and retain the original positional encodings. Keep the nonvisual positions and prompt intact. Under native totals the four readings are as follows.

| Reading | Surviving counts | Sums of assigned coefficients | Per-key multiplicative factors |
|---|---|---|---|
| B | 4, 4 | 4, 4 | 1, 1 |
| M | 4, 4 | 7, 1 | 7/4, 1/4 |
| C | 7, 1 | 4, 4 | 4/7, 4 |
| O | 7, 1 | 7, 1 | 1, 1 |

Compute both masks from the prediction before consulting any grade. Keep misses. When the second source wins, mirror both pairs of amounts. B and M share one exact pre-question prefix cache, while C and O share the other. In each decoder layer, from the first question token through decoding, add log(target sum / surviving count) to the scaled attention logit for each visual key in the relevant source. Leave nonvisual keys alone. Respect padding, causal masks, delimiters, original position IDs and the starting query. This intervention requires a surviving key in each source assigned positive weight. A zero count cannot be repaired by a log offset. Report fully dropped sources separately or use a fixed nonempty floor and include the original policy.

```python
from controls import four_conditions, key_offsets, mask_slice

for name, (counts, sums) in four_conditions((4, 4), (7, 1)).items():
    # Source labels in the compact prefix. Text and delimiters use -1.
    labels = [-1] + [0] * counts[0] + [-1] + [1] * counts[1] + [-1]
    offsets = key_offsets(labels, sums)
    start = len(labels)
    suffix = mask_slice(offsets, start=start, first_query=start, stop=start+3)
    step = mask_slice(offsets, start=start, first_query=start+3, stop=start+4)
```

The example returns additive causal masks for an unpadded three-token suffix and one generation step. See [the model implementation](rerun/programs/retained_bank.py) for a batched example. Preserve the chosen masks and all individual scores. Before accepting a result, check unit multipliers against the original runner, including full answer strings and truncations. Retain batch and precision details. Changing the execution path can change an argmax.

For a fixed nominal total T across widths K, multiply both assigned sums by T/K before passing them to `key_offsets`. In that variant B and O also change the global scale relative to language keys when K differs from T. The assigned coefficient sums depend only on the intervention. The actual softmax shares depend on the query, visual keys and text.

## Analyze a score table

Use Python 3.11 or later and the package in [requirements-analysis.txt](requirements-analysis.txt). Run from the directory containing this guide. The following example reproduces point estimates for the fixed-total receipt experiment.

```sh
python -m example.four
python -m example.diagnose export kceval3 --schedule fixed | python -m example.diagnose check -
```

The same check accepts a CSV file from another study. Use one reader, task, grading convention and nominal-total schedule in a single table.

```csv
group,request,width,B,M,C,O
pair01,forward,8,0,1,0,1
pair01,reverse,8,0,0,1,1
pair02,forward,8,1,1,0,0
pair02,reverse,8,1,1,1,1
```

The small CSV illustrates the schema. Two groups are insufficient for credible inference. Use stable identifiers with the same requests at each tested width. A group is the independent resampling unit. Put repeated questions, display orders and overlapping records from the same source in the same group. Use one request identifier per distinct observation in that group, including the order. Scores must be in [0,1]. The program rejects duplicates and unmatched widths. It cannot verify the provenance or masks of an external score table.

```sh
python -m example.diagnose check scores.csv
python -m example.diagnose check scores.csv --json
```

## Interpret the differences

* O minus B measures the joint change. At native totals it compares two unweighted allocations.
* C minus B and O minus M change the sites at each fixed choice of nominal sums. They also change contextualization during prefill.
* M minus B and O minus C change the sums on each fixed set of sites.
* M minus C ranks the two individual interventions. A positive value favors changing the sums. The subtraction is also the difference between the two gains over B.
* P and A average the two estimates for moving sites and for changing sums, respectively. P + A equals O minus B. A − P equals M minus C. I measures how the gain from one intervention changes with the other. These are algebraic contrasts between specified computations. They do not identify natural mediation fractions.
* The last contrast compares M minus C at the largest and smallest width. Check both endpoints and the paired change before claiming a reversal. No inference about an intermediate threshold follows.

Scores are averaged over requests within each group, then equally over groups. The console reports points on a 0–100 scale. JSON retains units of one. Intervals use one joint family of all nine contrasts at all widths and the endpoint change, 10,000 paired draws of complete groups and a maximum absolute standardized bootstrap deviation. Constant columns have no interval. This generic family and seed differ from the targeted tests in [RATES.md](RATES.md). An interval crossing zero leaves the sign unresolved. Include the cost of scoring, retained locations, extra prefill passes and actual wall time wherever making a resource comparison.
