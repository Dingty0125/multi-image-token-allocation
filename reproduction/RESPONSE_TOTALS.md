# Which annotated amount matches the model output?

For each [two-answer comparison](OUTPUTS.md), compare the completed prediction against both receipt totals using the original amount parser. This retrospective question concerns output values. Matching the other total does not show how a reader produced that answer. Ground-truth amounts never enter the selector or the decoding policy.

Use the same input order as in the observable-output check. Each anonymous mark contains one bit for a match to the requested total and one bit of value 2 for a match to the other total. Three denotes both matches. Zero includes different values and unparseable answers. Two receipts with identical amounts cannot produce a mark of 1 or 2. The package holds no predicted values, images, raw strings, token IDs or request identifiers in these files.

Run the analysis under the [CPU setup](README.md). Both executions and both reader sizes use the same 186 pairs. The table for width 384 is shared by both schedules.

~~~sh
python -m analysis.response_totals
python -m unittest discover -s tests -p test_response_totals.py
~~~

To reconstruct all memberships from the same four raw jobs as in [the output analysis](OUTPUTS.md), run the following and compare the decompressed files under `work/graded/switches` with the files in `data/switches`.

~~~sh
python -m rerun.response_totals --work work
~~~

For each width and execution, split the B-wrong O-right row by whether B returned the alternative amount. This split does not require any equality of output traces. Count M only, C only, both and neither within each part. Separate the two executions.

For the matched-width analysis start with both gains and the available tie and cap screens in both executions. Count forward and backward switches only when their direction agrees across the executions. Next require B to answer with the other amount in every observation. Then require every failure to match that amount. The two totals must differ. Separately intersect the [two-response and replay-ID subset](OUTPUTS.md) with agreement on the numeric identities. For exact-string grades a failed response must also be the alternative amount numerically to pass the latter check. An answer with different formatting can fail string equality while denoting the correct requested number.

All these sets were inspected after the outcomes were known. They illustrate what was paired within a measured request. They provide no evaluation of a detector of error types on unseen questions.
