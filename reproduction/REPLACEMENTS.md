# What does a replacement preserve?

A mean score cannot tell you which questions an allocator repaired. Start with three readings on each input. B is the balanced reference, O the allocator, and the third is your candidate. Keep the order, selector, budget, decoder and grader fixed. Include the inputs where the selector chose incorrectly.

From this directory, run with Python 3.11 or 3.12. The following commands use the standard library and the anonymous records.

~~~sh
python -BS audit_replacements.py --photos matched
python -BS audit_replacements.py --photos aligned
python -BS audit_replacements.py --photos hard
python -BS audit_replacements.py --photos split
python -BS audit_replacements.py --pages 7B
python -BS audit_replacements.py --pages Smol
~~~

The first two commands use the same [matched batch](MATCHED_S.md). The third and both page commands use the separate [Hard measurements](HARD_ALLOCATION.md). The fourth uses [independent multipliers](SPLIT_WEIGHTS.md) with the sites and prefix of 101 held fixed in all four cells. Each comparison uses one complete set of responses from its own batch. Photos exclude the calibration pairs. Page comparisons use the original two-page questions, with every reference retained. Add `--exact` to a page command for exact match.

## Read a row

For grades b, o and a between zero and one, divide a change in credit into three lengths. Here a positive part retains a number if it is positive and gives zero otherwise.

| Field | Per reference | Binary interpretation |
|---|---|---|
| score | a | Candidate succeeds |
| kept | Positive part of min(a, o) − b | Keeps an error correction made by O |
| other | Positive part of a − max(b, o) | Fixes an error both B and O make |
| lost | Positive part of b − a | Loses a success of B |

For any threshold, an answer succeeds if its grade reaches the threshold. The three changes occupy disjoint threshold intervals. Integrating their lengths gives **score = B score + kept + other − lost**. Compute the three lengths before averaging. A graded response may receive both kept and other credit.

For example, a candidate increasing 0.2 to 0.9 when O gets 0.7 earns 0.5 kept and 0.2 other. It loses nothing. Replacing that response by 0.1 would lose 0.1. Comparing at only one threshold would discard the other thresholds.

On the 3,132 matched photo requests, Keep gets 2,403 right. Its row reads 1,919 + 295 + 316 − 127. Rule 101 gives 1,919 + 353 + 230 − 113 = 2,389. The 14-hit difference combines a deficit of 58 on the allocator's corrections, 86 more shared failures repaired and 14 more prior successes lost. The [grading sensitivity](BASELINE_ERRORS.md) does not settle the overall ranking.

## Check the cue restriction

The second command keeps a cue when both recorded inspection passes see it on the designated image and neither sees it on the partner. It uses all four requests per cue. The positive and negative clauses and both image orders stay together. See [the inspection protocol](VISIBILITY.md).

There are 591 such cues on 449 evaluation pairs. Of 297 gains, Keep, 101 and X retain 219, 269 and 271. At 1,934 hits, X leads Keep by 68 and 101 by 65. Of the other 192 cues, some occur on pairs already represented. The two sets share 68 pairs. The primary comparison keeps both sets.

~~~sh
python -BS -m analysis.aligned_policy
~~~

This computes the counts and nine exploratory comparisons on the restricted subset. It compares 101 with Keep, X with Keep, and X with 101 on all successes, retained gains and errors shared by B and O. The original 157, 226 and 174 pair contributions include zeros for pairs with no qualifying cue. Each symmetric integer band contains at least 179/180 of the stratified empirical resampling mass. For the separate regrading range, flagged calls may succeed or fail and gain membership changes with them. These checks hold the two machine passes, records and calibration fixed.

## Check a different reader

Use one row for each reference and the same row order for every reading. Give each group and request combination a unique identifier. B and O must come first, followed by one or more distinct candidate names. Use integer, fraction or decimal grades in [0,1]. The program rejects missing values and duplicates. The identifier for the same question may recur in different groups.

~~~csv
group,request,B,O,alternative
A,1,0,1/2,1
B,2,1,1,0.25
B,3,0,0,0
~~~

Save the example as `scores.csv` outside the package. From the reproduction directory, use the corresponding path.

~~~sh
python -BS audit_replacements.py --csv ../scores.csv --weight groups
python -BS audit_replacements.py --csv ../scores.csv --weight rows
~~~

The first command averages within each group, then equally across groups. The alternative gets 56.25 points, including 25 kept, 25 other and 18.75 lost from a baseline of 25. The second gives each record equal weight. Its score is 125/3 points. A group should represent shared evidence, for example a connected component of documents sharing pages.

Add `--export` to any bundled command to write the same CSV layout to standard output. For round trips use equal rows for photographs and equal groups for pages. Printed photo scores are counts. Custom, page and all `--json` scores are points out of 100. JSON encodes the values as exact fractions. The export contains graded outcomes only. It cannot establish mask equivalence, actual inference cost or a confidence statement for another reader. The study-specific modules use extra records of ties, stopping, prediction and grouping for those checks.
