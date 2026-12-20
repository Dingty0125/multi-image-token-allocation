# When one source occupies four sites

This exploration uses the [receipt study](HISTORIES.md) as recorded. No new measurements, confidence intervals or tuning enter this calculation. Run the commands from this directory with [NumPy](requirements-analysis.txt) installed.

~~~sh
python -m unittest discover -s tests -p 'test_equal_sources.py'
python -m analysis.equal_sources
~~~

Each row fixes a reader, a width, a grade, an assigned weight and an orientation. The primary direction uses the 3B prediction. The opposite direction replaces it with the other slot. The prompt and target stay fixed. For each row the full set, two [menu subsets](ITEMS.md) and two preview outcomes appear under `scopes`. Each combination is a reuse of the same records. The 16 preview mistakes remain in the full set. No decision uses the annotated slot. Compare strings or token classes only within a single question.

## What do the four bits mean?

| Bit | Recorded reading | Visual sites in the prefill | Visible visual sites after it |
|---|---|---|---|
| U | U, with its original features and the indicated weight | K | K |
| A | copyU, with four occurrences of each surviving source on the less populated side | K | K |
| D | hidecopyU, from A's pre-question cache | K | 5K/8 |
| F | a fresh prefill with one occurrence of each source | 5K/8 | 5K/8 |

Counts list the selected side first. U keeps K/2 original post-merger indices on each side. A uses K/2 and K/8 distinct indices. Each of the latter supplies its own position and three others. On this image the j-th extra position gets the source at rank floor(j/3) among the K/8 original sites in raster order. The replacement takes place before the decoder computes any keys. D masks all three additional positions after prefill, retaining the one at the source's own coordinates. F omits the additional positions throughout. All position IDs come from the same original sequence. Nonvisual markers remain present in every case. Earlier contextualization and batch shape can differ on F.

Use the same nominal image totals in all four readings. Weight 0 gives 192 and 192. Weight 1 gives 336 and 48. If the total on the image carrying repetitions is t, one repeated source receives four times t/(K/2) in A when the coefficients are summed. It receives t/(K/8) at its original position in D and F. Each selected source keeps the same coefficient in A, D and F. This is a statement about **nominal multipliers**, before the logits enter the softmax. The float computations of the log offsets and their effects on attention can differ.

If the keys after rotary encoding and the values were identical within each group, replacing four contributions with one of multiplicity four would preserve the attention output for any fixed query in exact arithmetic. With that hypothesis at every layer, a common cache and deterministic suffix rules, the A and D suffixes would agree by induction. Equal post-merger inputs need not produce those identical keys and values. This conditional argument does not compare A to the independently computed F, and it does not apply the uniform rule to copies in V.

## Reading the output

- `levels` counts successes. `changes` lists all six pairs. For AD, left means only A succeeds and right means only D succeeds. Net subtracts right from left. Tokens, text and grade count disagreements. Pairs counts receipt pairs with at least one changed grade. Clear requires neither relevant call to have a generation cap or a tied maximum at any step.
- `path` uses the order A, D, F. A change in both steps returns to the initial binary grade. Its two possible patterns are 010 and 101. Each cell gives the observed count and its clear subset.
- `UADF` gives all sixteen joint patterns including intact U. Each reports requests, receipt pairs with such a request, the two clear counts and the number of requests that can reach the pattern by regrading flags. These last counts can overlap.
- `unique` subtracts 1011 from 0100. Pattern 0100 is a correction unique to A. The reverse, 1011, is a loss unique to A. We also count 0101, where A and F correct the failure of U but D misses. For each request the calculations of lo and hi allow one consistent binary grade per tied or capped call. They minimize and maximize the signed contrast jointly across the two target cells. Since distinct requests have separate calls, the sums of request extrema are attainable under this convention. These ranges do not cover arbitrary changes of the arithmetic backend or unflagged numerical effects.
- The archive stores a single U0 for the identical balanced reads. The shared value counts once in each four-way comparison. Different widths, orientations and grades must never be added as if they were independent samples.
