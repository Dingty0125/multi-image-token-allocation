# A two-answer example

Use the 186-pair [receipt protocol](RECOVERY.md) and the [four-arm grade table](REPORTING.md). Run from the root of this reconstruction with the analysis requirements installed.

~~~sh
python -m analysis.answer_classes
python -m unittest discover -s tests -p test_answer_classes.py
~~~

An observed response is the stripped decoded string, generated length and true cap status. For each request separately label equal responses with one common integer. Use B,M,C,O in that order for each of 96 at total 384, 96 at total 96, then 384 at total 384. Repeat the twelve labels for the second execution in the same namespace. A separate list of twelve numbers retains equality of generated ID sequences for the second execution only. Arbitrary relabeling would leave every comparison unchanged. The raw builder can regenerate this data without sharing text or token IDs. Use the same parent jobs as the earlier trace study.

~~~sh
python -m rerun.answer_classes --work work
~~~

Compare work/graded/switches/outputs3.json.gz and outputs7.json.gz with their counterparts under data/switches after decompression. The packaged analysis uses the latter. It checks all per-arm labels against the independently constructed classes for B and O and every aligned grade against its class.

Start with the identical endpoint subset in [the earlier analysis](RECOVERY.md). Require a gain B=0, O=1 at both widths in both executions, no cap or available tie flag on any of the 16 observations and constant B and constant O output triples. Original data have first-choice flags, repeat data have every-step flags. Require the eight observations to agree between executions. Then restrict every success to the O triple and finally every failure to the B triple. Repeat the latter check with the additional condition that ID sequences in the second execution separate the same two classes. Earlier output IDs are unavailable.

For distinct observed triples X and Y, a forward example has the following pattern in each execution, with X wrong and Y correct on this request.

| Retained positions | B | M | C | O |
|---|---|---|---|---|
| 96 | X | X | Y | Y |
| 384 | X | Y | X | Y |

The backward case exchanges the two rows. The labels are local to the request. The field other counts all double gains within a given subset that fail both directions. This is an illustration found after inspecting the endpoints. It is inappropriate to divide the number of forward witnesses by the small filtered count and infer how often the switch occurs outside these records.
