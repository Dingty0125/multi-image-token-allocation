# Switches in a larger batch with more alternatives

Run from the reproduction directory with NumPy installed.

```sh
python -m analysis.reversed_menus
python -m unittest discover -s tests -p test_reversed_menus.py
```

This retrospective check uses all 1,488 requests on 186 receipt pairs. It links the original and repeat predictions by receipt pair, display and prompt, checking slots, references to the source side, equal-total markers and the recorded drift flags across the 21 shared columns. The checksums bind the anonymous input order. Both schedules use the same high endpoint. The base definition and the opposite direction q are given in [the seven-action comparison](REVERSED_GAINS.md). Both layouts use the same preview.

In a forward switch B fails at both widths and O(p) succeeds at both. On the smaller width, C(p) succeeds and M(p) fails. On the larger width M(p) succeeds and C(p) fails. All four arms here use the same conventions as the original 7 to 1 comparison. Reverse interchanges M and C. The following levels each keep the previous requirements.

| Level | Additional requirement in the repeat |
|---|---|
| base | None |
| seven | M(q), C(q) and O(q) all fail at 7 to 1 at both widths |
| opposed | At each width those three actions also fail at 5 to 3, 3 to 1 and 15 to 1 |
| full | For the isolated intervention that loses at a given width, every other ratio favoring p also fails at that width |

An unused output from a winning arm has no restriction. Per width, Full fixes 19 of 25 grades in the repeat. It requires two passes at the original ratio, a failure at B, twelve failures on q and four failures for the losing isolated action on p. It provides no evidence on ratios outside that list.

Read the output by reader size, schedule, switch direction, grade and event. The last key in e.g. `3.fixed.forward.both` can be `matched.full`. This matches Seven on the original execution and Full on the repeat. For matched Base check Base in both. For all other matched levels check Seven in the original and the named restriction in the repeat. Do not add these nested counts. The two rows for single grades use amount comparison and trimmed case-insensitive string equality. Both takes their intersection for the same request.

Observed uses all required archived grades. Forced counts requests where the event survives every allowed change to those grades. Possible counts requests that could qualify for some allowed change. For each required pass or failure a tie or a cap allows either grade. The original layout records ties on the first token. The repeat records them at every generation step. Unused calls, even when flagged, cannot alter a membership. Each required coordinate is distinct. Thus forcing requires all required outcomes correct for the event and unflagged. Possibility requires that each disagreement be flagged. Across grade rules the script reports only observed and forced intersections. It makes no claim that one output could attain both upper endpoints.

For 3B at fixed total weight, 41 requests satisfy matched Seven on both grades and 24 are forced. Matched Full gives five and one. Only 3B at fixed total weight has a forced matched Full forward switch under both grades. One of its five observed cases meets that requirement. These counts refer to grades. The stronger response-identity tests use separate comparisons. They concern multiple outputs of one model on the same questions, with no estimate of how frequent the event might be in another sample.
