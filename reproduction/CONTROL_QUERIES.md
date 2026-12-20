# Access to control answers when evaluating gains

For the main comparison of overall performance and performance on gains, retain the complete four responses in the [protocol](PROTOCOL.md). The following smaller record serves a different request. An evaluator asks which isolated action also succeeds where a joint change improved the grade. The evaluator has the original B and O outputs on every request and chooses which M and C records to obtain.

## Use the rule on one pair of observed outputs

~~~python
from analysis.control_queries import request_controls, grade_query
from analysis.gain_queries import single, linked

# True asks for both isolated answers. The rule sees no target.
assert not request_controls("cord", "12.00", "12", "score")
assert request_controls("cord", "12.00", "12", "union")
assert not request_controls("photo", "blue", "blue", "union", "raw")

# When grades are available before selecting records.
assert not grade_query(1, 1)
assert grade_query(0.5, 0.75)

# The score vector uses B, M, C, O. No gain means controls can be absent.
assert single((1, None, None, 1))[-1] == 0
assert linked((0, 0, 1, 1), (0, 1, 0, 1))[3] == 2
~~~

The text rule assumes the scorer is deterministic and sees the same references on all arms. The input is the stored prediction string. Keep the original capitalization and whitespace until the scorer performs its operations. The case-sensitive raw comparison works for both grading rules. The comparison forms and guaranteed rejection checks below apply to the pinned tasks and references only. The function requests both controls when the task or rule is unknown. Supply the known contract only if it applies. An absent string is an error.

| Stage | Query condition |
|---|---|
| full | Always |
| raw | B and O are different stored strings |
| form | B and O have different forms under the chosen scorer |
| safe | Their forms differ and O avoids a known rejection |
| graded | The observed O grade exceeds B |

For the safe stage, the rejection test is sufficient. There can be other reasons an answer is wrong. The default photo form is the normalized answer in polar_design3. Its designated label is nonempty in that form. The receipt form is the integer in hundredths or the failure result of cord_design.amount. Zero is valid. Eligible totals parse. For both document grades use lowercase and strip outer whitespace. Reject empty and none. For literal photograph and receipt scores use strip then casefold and reject only empty predictions. In particular an amount that fails to parse can still pass the literal string test. The union queries a record when either rule requests it. B and O grades or predictions are held fixed. The image choice was made by the earlier preview. No predictor uses these access rules.

## What can be computed

Let I be the threshold interval (b,o] and let it be empty whenever o is at most b. For each threshold in I place its infinitesimal mass in the cell of M and C passes at the same threshold. An empty interval contributes zero to each cell. Any two widths admit a transition matrix by intersecting every pair of their four cell intervals. Low-only and high-only mass still use their own controls. Keep the original group and request weights. G, H, R, the two directions, common-gain contribution, entries and departures are exactly the [gain-only comparisons](PORTABLE.md). R is undefined for G equal to zero. A union table evaluates the two rules separately.

With positive row weights and only B and O grades given, each hidden isolated answer on a positive gain is necessary to obtain exact H for every possible completion. If M is omitted, assigning it the B or the O response changes H by the row weight times (o − b). All answers that were queried can stay fixed. Apply the same argument to C. This assumes each unseen record is free to vary independently and there are no supplied aggregate control scores or linked copies. Even an adaptive query procedure cannot distinguish the two completions from the observed answers. This argument is for exact H, not for a sign alone. There is no minimality result for the text rules.

When B and O are both wrong, the M and C grades could be 1 and 0 or 0 and 1. The outside contribution and the overall ranking can change under that choice. The reduced output therefore has no estimates for full M and C grades, margins or outside contributions. It cannot certify the effects of arbitrary rescoring, including changes to the grades of tied or capped answers. Use the full input schema for the complete checker. Do not substitute zeros for unavailable records in it.

## Replay and provenance

Run these from this directory using the analysis environment. The trusted projections must read the joint archives. The text selection step works only on B and O strings and the score contract. The projected grade estimator can receive M,C grades only on permitted rows. A separate full-table calculation checks the answer. The comparison counts apply to stored records. A real change to batch size, cache or order may change an answer or the cost of computing it.

~~~sh
python -m unittest discover -s tests -p test_control_queries.py
python -m analysis.control_budget
python -m analysis.gain_queries
~~~

The [predicate records](data/access) retain no strings. Each row lists a sequential anonymous request index, the group, predicted slot and seven integers in the order n1 through n4 then f1 through f3. From the low bit up, they mean identical raw strings, identical default forms, default rejection of O, identical literal forms, literal rejection of O. Neither a mismatch nor passing the rejection check establishes a gain. In the budget output, patterns count neither, literal only, default only and both query decisions. Each selected row queries one M and one C. All rows retain B and O. The replay reports levels once per grade and the request, group, panel and derived comparisons, along with maximum discrepancies. The four cells in each matrix use M,C in binary order 00, 01, 10, 11.

To reconstruct the predicates from the original sweep and the matching cue and page preview files, use the original [width](RATES.md) and [receipt](RECEIPTS.md) archives. If using fresh reader outputs, also regenerate the preview and grade records for that execution. The local check used Python 3.12.13, Unicode 15.0.0. The default input for preview scores is this directory's data folder.

~~~sh
python -m rerun.control_projection --work work --dest work/graded/access --data data
~~~

The exporter sorts blocks by their anonymous keys and retains gallery and question order. It checks original mask addresses twice and tests the two readers for identity of their underlying requests. The selector always uses the 3B preview scores for these comparisons. The original direction-change flags in the grade files describe opposite image choices within an action and do not test equality of B and O.
