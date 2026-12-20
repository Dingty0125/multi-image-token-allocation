# One request under several competing allocations

A [matched recovery](RECOVERY.md) has B wrong and O correct on the same request at widths 96 and 384. A forward switch has C alone correct at 96 and M alone correct at 384. For each of these successful actions, leave the prediction and strength at their measured values. Give the competing intervention, evaluated on the same request and width, the best answer it attained in its measured set. The two families have separate maxima.

| Size of each set | Alternatives within M or within C |
|---:|---|
| 2 | Balance and the selected 7 to 1 action |
| 3 | Balance and both directions of 7 to 1 |
| 9 | Balance and both directions of 5 to 3, 3 to 1, 7 to 1 and 15 to 1 |

A forward witness in the nine-choice test requires a correct answer from selected C at 96 when **all nine** M actions fail, and a correct answer from selected M at 384 when **all nine** C actions fail. Each opposite direction has the symmetric definition. A less restrictive comparison lets both sides attain their best available answer. Maxima are scored with the answer key separately on each request, so they represent hindsight. The selected action never receives that key.

Only the second execution covers all strengths. Matching to the earlier execution imposes the same switch at the earlier selected ratio. A forced event must hold for every choice of grades on available ties or true length caps. The original execution records first-step ties, the later one any-step ties. For an isolated win, B and every opposing action must be certainly wrong, O and the selected arm certainly right. An uncertain action elsewhere on the winning side has no effect. For a win by the maximum, any one certainly correct action on its side suffices. The checks for doubles alone use just B and O. Thus forcing a double does not screen every intermediate response. The [strict illustrative subset](OUTPUTS.md) separately requires unchanged observable identities in the two recorded batches and a consistent repeat token partition. Its [numeric check](RESPONSE_TOTALS.md) compares both values with their respective receipt totals.

## Run the calculations

Use the [analysis setup](README.md) from this directory.

~~~sh
python -m analysis.matched_controls
python -m analysis.split_example
python -m unittest discover -s tests -p test_matched_controls.py
~~~

The first analysis reconstructs both sets on 1,488 requests per reader. The second checks the one request passing all three restrictions on both grading conventions in both recorded layouts, with all nine opposing actions available in the later layout. It uses anonymous row 1257 (zero based) in the 3B panel under the fixed total. Rebuild its additional within-question equality classes from the same archives as the [two-response experiment](OUTPUTS.md).

~~~sh
python -m rerun.split_example --work work
~~~

Compare the decompressed `work/graded/switches/selected-answers.json.gz` with the corresponding file under `data/switches`. Each width uses B, O, eight M and eight C results in that order. Within each set the predicted 7 to 1 action comes first, then the other seven actions sorted by share index and displayed slot. Balance is a shared alternative. B and O are constant across widths in this example. In the selected four-arm comparison only two outputs occur. Across all 36 actions a third decoded response represents the requested numerical amount but fails string equality.

The example was found after inspecting the earlier runs. The results apply to the tested policies and the indicated execution layouts. They cannot rule out an answer under intermediate strengths or arbitrary masks. Reader-specific failures and the outcomes without the strict screen belong beside this example.
