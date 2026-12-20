# How much of the same improvement survives?

Run the following from the reproduction directory with Python 3.11 or 3.12. This small check uses the standard library and the bundled per-record grades.

~~~sh
python -BS shared_improvement.py
python -BS shared_improvement.py --panel 7B-exact
~~~

## Read one comparison

For Table 2 use O as baseline, Hard as reference and Z as candidate. In this order the first scores 2,186 on photos. Hard gains 389 and loses 79, finishing at 2,496. Z recovers 328 of the 389, misses 61 and gains 28 elsewhere. Subtracting 76 lost successes gives 2,466. The overlap is 328/389 or 84.32%. The ratio of net changes is 280/310 or 90.32%. Only the first calculation asks whether the same corrections survived.

The two page rows use each original component's mean, weighted equally over components, expressed in ANLS points. The recovered fractions are 8.64% and 27.95% for Qwen 7B and SmolVLM2. Compute each share from the exact totals. The headline percentages round once to one decimal. The options `--panel 7B-exact` and `--panel Smol-exact` switch to one vote per record and exact match. These reproduce the 6 of 48 and 1 of 3 counts. Every built-in panel uses the selected orientation including preview errors. The photo panel excludes calibration.

## Reverse the comparison

For each request compute g = max(h − b, 0) for the reference and u = max(z − b, 0) for the candidate. Their common credit is min(g,u). Sum with the same weights to get G, U and R. For positive denominators R/G = (U/G)(R/U). The paper uses J for the same quantity labeled R in the data. The output reports `other_gain` (U), `volume_ratio` (U/G) and `reverse_share` (R/U). A zero denominator gives null.

| Panel | G | U | R | U/G | R/G | R/U |
|---|---:|---:|---:|---:|---:|---:|
| Photos 7B | 389 | 356 | 328 | 91.52% | 84.32% | 92.13% |
| Pages 7B | 4.916300 | 0.489391 | 0.424741 | 9.95% | 8.64% | 86.79% |
| Pages Smol | 3.835345 | 1.917773 | 1.071978 | 50.00% | 27.95% | 55.90% |

All calculations precede rounding. On 7B pages a candidate gaining only 0.489391 points can cover at most 9.95% of 4.916300 points to the displayed precision. Hard covers most of Z's improvement in both 7B panels. The reverse comparison is descriptive. The two checks in Table 2 concern a majority of G. None tests equality of reverse shares.

To repeat the post hoc cue check use the following commands. Every grade is from the Hard batch. We join the earlier cue filter by group, display and iteration, checking O and Z on the common requests. Neither filter changes the preview.

~~~sh
python -BS shared_improvement.py --panel photos --cues supported
python -BS shared_improvement.py --panel photos --cues other
~~~

Two passes from the same model family support 591 cues. On those 2,364 requests, Z retains 227 of 275 improvements. The other 768 requests give 101 of 114. A pair with two cues can enter both subsets.

## Recover bounds without a three-way join

The function `pairwise_bounds` needs seven totals in one common unit. Record total weight, the three weighted scores and the sums of the positive parts of h − b, z − b and h − z. Compute positive parts per request before summing. Only the last three quantities require matching two policies at a time. See Section B.4 for the eight cells and their nonnegativity constraints. Call this function once on the pooled totals or once per group and sum the resulting endpoints. If you retain just the aggregate score for each policy, these inputs are missing.

The `bounds` output gives intervals for R in the original units and the number of groups with distinct endpoints. On photos the pooled range [297,356] narrows to [327,328] with three pairwise tables per photo pair. Only group 464 admits more than one count. On 7B pages all component intervals collapse. The bounds recover 0.424741 points to six decimals. On SmolVLM2 three components have a nonzero width. The grouped range is approximately [1.059745,1.163122] points. Use `--json` for exact values throughout.

For binary unit counts every integer in the range is feasible given just those margins. For fractional grades the bounds ignore restrictions from the original record weights, possible grades and ties. An interval of positive width can be conservative. A singleton identifies the total on recorded grades. Neither calculation recovers the individual affected requests in general. These are identification bounds, separate from resampling uncertainty and grade sensitivity.

## Two measured examples with identical totals

Use the two Single groups below in the Hard batch. I selected them after looking at scores to illustrate the difference between a total and a retained correction. The four digits are the actual hits in export order, with 1 for correct and 0 for incorrect. The two displays have two requests each. All eight previews match the designated image. None of the 24 grades is marked for a tie or length cap.

| Export group | O | Hard | Z | O error repaired by Hard | Repaired by Z too? |
|---|---|---|---|---|---|
| 199 | 1011 | 1111 | 1110 | Second request | Yes |
| 235 | 1110 | 1111 | 1110 | Fourth request | No |

On each pair O gets three, Hard four and Z three. In 199, Z corrects the same error but loses the last answer. In 235, Z reproduces O's four grades. These examples have equal policy totals. Their pairwise disagreements differ. Use the full panel for the reported share.

To check the eight rows, run `python -BS audit_replacements.py --photos hard --export` and look up the first-column identifiers 199 and 235. Read the columns O, Hard and Z by name in that order. Each group uses the request order 0-0, 0-1, 1-0, 1-1.

## Try another application

Freeze the base policy, the policy whose improvements matter and the proposed replacement. Evaluate all three on the same requests with the same eligibility, references and scalar grader. Assign group and request IDs before looking at scores. For visual compression record the sites, prefix and suffix weights separately. Use a shared preview when asking about allocation at a given choice. The script cannot check that your interventions isolate the intended change.

Use a CSV with unique pairs of group and request IDs, one row per scored reference. Grades can be whole numbers, decimals or fractions between zero and one. The remaining columns can appear in any order. Here the candidate keeps the reference correction, solves a different question and loses a previous success.

~~~csv
group,request,baseline,reference,candidate
A,1,0,1,1
B,1,0,0,1
B,2,1,1,0
~~~

For a file named `scores.csv` in the parent directory, try

~~~sh
python -BS shared_improvement.py --csv ../scores.csv --counts
python -BS shared_improvement.py --csv ../scores.csv --weight groups --json
~~~

The default gives equal weight to each record, reporting points out of 100. Use `--counts` only with binary grades and equal record weights. The second command weights groups equally, averaging their own records first. A group with many examples then has the same total weight as a small group. An empty group contributes no rows.

To inspect an alternative on the stored photo grades, start with a [replacement export](REPLACEMENTS.md) in a new scratch location. The three names after `--roles` specify the baseline, reference and candidate in order.

~~~sh
python -BS audit_replacements.py --photos hard --export > ../photo-scores.csv
python -BS shared_improvement.py --csv ../photo-scores.csv --roles O Hard Z --counts
~~~

## What is guaranteed by this calculation?

On grades b, h, z compute the reference improvement g = max(h − b, 0) and shared improvement r = max(min(h,z) − b, 0) before aggregating. With totals G, R, the candidate keeps a majority exactly when 2R − G is positive. On interval grades this measures the shared part of a score increase. This does not require identical predictions. A partial improvement can count in both columns. For example, if the baseline earns 0.2, the reference 0.6 and the candidate 0.7, the candidate keeps 0.4 and adds another 0.1 on that same question. The command returns exact rational strings with `--json`. The field `credit` is 2R − G, `share` is R/G and `net_ratio` divides the two changes after losses. A zero G or a nonpositive reference net leaves the respective ratio undefined, shown as null. The net ratio can fall outside [0,1].

These are point estimates. For grouped resampling and possible changes to marked grades see [site credit](SITE_CREDIT.md). For the separate retrospective checks see [grade scales](CREDIT_SCALE.md) and [preview mixtures](PREVIEW_MIX.md).
