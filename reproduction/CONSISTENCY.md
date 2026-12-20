# When can tuning the split close a gap?

The [four-ratio comparison](STRENGTH.md) asks which intervention works better when both policies use the same predicted image. A second question gives one side every correct answer and permission to choose an allocation separately on each request. That is a liberal ceiling. A single cue appears four times, so four independent choices could contradict each other.

These follow-ups reuse the 186 receipt pairs. The 3B ratio panel and the initial 7B development check were known when these analyses were specified. The 7B ratio outcomes were still unseen. Neither follow-up adds data. Run these commands from the code root for a reader with a corresponding file under `data/strength`. Replace the model number with 7 for the larger reader.

```sh
python -m analysis.consistent --model 3
python -m analysis.consistent --model 3 --precision --full
python -m analysis.bounded_grades --model 3
python -m analysis.strength_flags --model 3
```

## A fixed choice against an answer-informed allocation

The fixed policy favors the preview prediction by 7 to 1. C changes the number of positions with equal nominal sums and M changes the sums with equal counts. Its rival gets to use the other intervention at 5 to 3, 3 to 1, 7 to 1 or 15 to 1 in either direction, plus the balanced baseline. This gives the rival nine options for each request. Its score uses the reference to take the best attainable sum of grades within each allowed set of choices. The three-option diagnostic retains only the original 7 to 1 strength and B.

Take two images A and B and a cue present on A. An allocator might infer that the cue belongs on A and assign 75% of a resource to the requested image. The four requests then receive the following fractions. All fractions describe allocation decisions. They need not match measured attention.

| Order | With the cue, left share | Without the cue, left share |
|---|---:|---:|
| A, B | 75% | 25% |
| B, A | 25% | 75% |

Changing the indicated image to B flips the two percentages throughout. Choosing the balanced decision makes each entry 50%. The predictions need not be correct. The signed preview used here obeys the two symmetries on every cue. This property is checked before aligning the labels of the rival's choices.

| Restriction | Which requests share a decision? | Choices per cue |
|---|---|---:|
| Both | Both polarities and both image orders | 1 |
| Swap | The two orders separately within each polarity | 2 |
| Complement | The two polarities separately within each order | 2 |
| Free | Each request has its own decision | 4 |

A shared decision describes an image identity before swapping and before accounting for negation, together with a share. Even this restricted rival can choose differently for the two cues of one pair. It may also choose differently at each width. We impose no symmetry on reader answers or hidden states. A real allocator may condition its confidence on the negative wording or display position. Those behaviors can violate one or both restrictions.

For each reader and grade, compare the predicted C against all four M ceilings and the predicted M against all four C ceilings at the three combinations of width and nominal total. The simultaneous family contains 24 differences. The main restricted comparison requires C above the rival with both constraints at fixed low and M above the corresponding rival at high. A nonpositive lower limit means that the required advantage is unestablished. A strictly negative upper limit is stronger evidence in the opposite direction. The unrestricted estimates agree with the earlier [finite comparison](ASSIGNMENT.md), whose intervals use a different family.

## How many decisions would have to change?

Suppose the highest attainable number correct is V under some consistency rule and U with no rule. Permit any table of allocation decisions within b request edits of a consistent table. One edit replaces an allocation, including its strength if desired. For binary grades and equally weighted requests the sharp maximum is

    min(U, V + b).

Each replacement adds at most one success. For the converse, take a maximizer with V correct. All of its successes are achievable without the rule. There are exactly U − V further requests on which at least one stored option works. Replace a failed decision on as many of them as the budget allows. This constructs the bound. A randomized budget gives the same piecewise-linear upper bound in expectation by concavity and mixing adjacent integer budgets.

The field `edits` is null when even U cannot match the fixed policy. Zero means that some consistent table can match or exceed its total. These are descriptive counts for this sample. They do not estimate the performance of a rule that lacks answers. They count changed allocations, which can include an adjustment of strength without a change in direction.

## A separate check of uncertain decoding

The flags inventory starts from the 20 original differences, 27 supplementary contrasts and 30 finite-menu comparisons for each grade. It counts the contrasts whose original simultaneous intervals exclude zero. Among those, it counts how many sample ranges for arbitrary regrading of marked answers include zero. The two counts answer different questions. A possible zero within the range of marked answers does not change the recorded grades. Rerunning the bootstrap at higher precision checks the simulation and leaves the uncertainty about the marked answers intact.

Take the [20 original differences](STRENGTH.md). For every capped answer or top tie recorded at any generation step, allow its binary grade to change arbitrarily. Merge coefficients for shared outputs before varying them. For each contrast sum its minimum and maximum contributions within a request, then average the extremes within a receipt pair. This gives 40 columns. The two limits for each contrast can be attained separately. They need not be attained simultaneously across contrasts.

The sample extremes give the worst possible values on the observed records. The reported outer interval uses the lower simultaneous limit of the lower extreme and the upper simultaneous limit of the upper extreme. The latter calculation also accounts for paired sampling variation. It is a sensitivity check. It makes no allowance for unflagged numerical errors. Giving a flagged answer an arbitrary grade can be much more pessimistic than changing the tie-breaking order.

Both families resample intact image pairs 10,000 times. The consistency family uses seed 270104 and the extreme-value family uses 270105. Each computes a simultaneous 95% band from the maximum absolute standardized deviation. A second calculation uses a million draws and exact conditional bootstrap standard deviations for the means. In the full checks a claim requires the same directional support in both computations. Constant columns do not establish a sign. Grading conventions and readers are analyzed separately. These bands address the indicated families only.
