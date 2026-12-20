# When to begin weighting the visual keys

Changing the number of sites affects the states cached before the question. A log weight applied only when reading the question leaves these states alone. Applying it during the visual prefix can change them. The controls can then give different answers even with identical endpoint grades.

For the linked measurement on original MP-DocVQA questions see [the two-page protocol](PAGE_ONSET.md). The document measurement uses a fixed 3B preview and both weighting starts together. The photo comparison below uses each reader's own preview and earlier paired grids.

## Reproduce the photo example

Run from the reproduction directory with Python 3.11 or 3.12, with assertions enabled. These commands need only the standard library. Use new paths for the two CSVs.

```sh
python onset_example.py
mkdir -p work
python onset_example.py --export P > work/photo-p.csv
python onset_example.py --export Q > work/photo-q.csv
python onset_example.py work/photo-p.csv work/photo-q.csv
```

The last line of the photo example checks how much the separate histograms identify. Among the 134 shared gains, the 73 C-only cases at P and 65 M-only cases at Q overlap in the forward switches and exclude the reverse switches from their union. Their difference in switch counts is at least 4. If we also know that 90 gains change cell, the lower limit becomes 17 because each move except a direct switch adds at most one toward the observed change of 107. The upper limit in both cases is 65. The function `photo_bounds` verifies three explicit witnesses for the pooled histograms. The observed net is 23. These limits allow rearrangements across groups.

Run `python -m analysis.onset_release` for the same display requests with the two histograms fixed separately for every pair. The program lists all net counts compatible with these margins. It enumerates distinct assignments to at most eight gain slots in each pair and combines their movement counts and net contributions. Also retaining the total movement over the panel imposes one condition on the final sum. Retaining movement in each pair imposes a condition before summing. Neither release stores the full linkage. On this panel, the separate histograms do not determine the total number of moves. Computing the observed total requires information that links the outcomes on the same requests.

P starts weighting at the first causally visible visual key. Q starts at the first question token. In each layer, a visual key on image i contributes its usual unnormalized term multiplied by the assigned sum for i divided by its **final** retained count. Do not divide by the number of sites visible so far. Text and delimiter keys have unit multipliers. The first nine-cell grids use a neutral prefix cache at each count under Q. P computes the prefix with the corresponding weights. A difference between procedures can involve cache handling as well as the changed offset.

With a native total of 288, read the balanced slots B, reweighted balanced sites M, shifted sites with balanced sums C and the joint change O. The first image's retained count and assigned sum range independently over 36, 144 and 252. Each request keeps that reader's own 96-site preview decision, including mistakes. The row and column orders below are neither control, C alone, M alone and both.

| P before the change | Q neither | Q C alone | Q M alone | Q both |
|---|---:|---:|---:|---:|
| Neither | 7 | 0 | 9 | 0 |
| C alone | 6 | 18 | 24 | 25 |
| M alone | 1 | 1 | 9 | 0 |
| Both | 0 | 1 | 23 | 10 |

The 7B photo reader has the same 134 gains among 1,088 requests. Of these, 90 move. The signed count moves from −62 to +45. Direct switches contribute twice the difference between 24 and one, giving +46. Other moves add +61. The full-panel signed recovery contribution rises by 100 × 107 / 1,088 = 9.83 points. Dividing by 134 answers a different question about the conditional rate on gains.

## Use two new files

Use the same seven-column header in both files.

```text
group,request,width,B,M,C,O
```

Each file must cover exactly one positive integer width with a unique request ID per row. The same IDs, group memberships, width and endpoint grades B and O must agree across files. Row order can differ. Write grades as numbers between zero and one. The program checks these conditions. Establish separately that the request, prediction, ranking, grader and other intended settings match. A shuffled list of grades with incorrect IDs can pass purely structural checks.

The first file defines the rows and the second the columns. The JSON field `counts` gives raw counts for binary grades. The field `weighted` integrates over the common gain interval from B to O, giving each group equal weight and each request within a group equal weight. Its sum is `gain`. The signed difference M minus C on this interval, averaged over the **whole** panel, is `H_first` or `H_second`. The difference `change` equals `direct_contribution` plus `other_contribution`. These outputs are fractions. Multiply by 100 for points. If B or O changes, retain all rows and use a membership decomposition such as [the linked grade calculation](PORTABLE.md).

## Check the full historical analysis

Install the analysis dependencies from [the guide](README.md) for NumPy.

```sh
python -m rerun.onset_history
python -m analysis.onset_displays
python -m analysis.onset_order
python -m analysis.onset_exact
```

The first command reconstructs four settings from `data/grids/mheval{3,7}.json.gz` for photographs and `mceval{3,7}.json.gz` for test receipts, each with its own preview. The file `data/onset_history.json.gz` contains the extra literal grades, first-step ties and cap indicators. The replay checks the grid digest and all three diagonal copies of the scores and flags at each request. It uses 100,000 paired resamples, drawing whole image pairs within each dataset. One family covers P, Q and Q minus P for each reader, dataset and grade. It is retrospective. Use PCG64 with seed 261397 for photographs followed by receipts. The scale of each statistic is the sample standard deviation of its 100,000 draws with divisor 99,999. Standardize each deviation from the observed value and take the maximum absolute deviation over the 24 statistics on each draw. The common multiplier is the 95,000th smallest maximum. Fixed-input bounds enumerate all binary grades on flagged calls, recomputing gain membership. They share the two copies of each endpoint except in the explicitly separate variant.

The second command pairs displays by group and prompt. Of 544 questions on 7B photos, 24 improve under O over B in **both** orders and 86 in one order only. Among the 24, a control passes the joint requirement if it succeeds in both orders. P gives M 3 and C 19, Q gives M 14 and C 7. Five questions pass first with C alone and then with M alone under this joint rule. None repeats the full switch separately in each display. A control can fail the joint rule while still answering correctly in one order. These counts use the same records as the first command.

The last two commands are exact constructions. At fixed assigned sum the mean opener signal can rise with site count under P and fall under Q. The simple linear decision at 288 sites uses a threshold of 33/8 plus the assigned first-image sum divided by 288. A different decision tests the two-budget pattern on the full finite grid. A consistent signature can be realized by a constructed reader without any site variation within an image. These examples do not describe how a particular pretrained model reached an answer.

### Regrade a local inference run

Follow [the GPU setup](RERUN.md) for photos, receipts and both readers, then inspect the dependencies below before running any job. Add `--run` to the jobs command only to perform missing inferences on a prepared machine. The next two commands require all four completed runs.

```sh
python -m rerun.jobs mheval3 mheval7 mceval3 mceval7
python -m rerun.onset_export --work work --output work/graded-onset --require-identical
python -m rerun.onset_history --data work/graded-onset
```

The export recomputes the preview choices, both grade rules and flags from the paired outputs. The optional equality check compares with the anonymous archive. The historical replay also checks the original preview-error counts and overall signed differences. A fresh execution can differ. Keep its files separate and check the new score arrays before drawing conclusions.

## Ten human answers per photo

```sh
python -m analysis.onset_votes
python -m analysis.onset_rules
```

The first command pairs `data/onset_votes.json.gz` with each original photo grid and the flag supplement. A row contains anonymous indices, an indicator for disjoint human answer sets and the numbers of nonempty matches in each of the two nine-cell grids. The target is the image requested by the prompt, even when the preview chose the other image. Only the grading step uses its human answers.

Both commands report summed credit before averaging. In `onset_votes` only, divide the integer fields under `fraction` and `consensus` by ten first. For a prediction matching v of the ten answers, those rules assign v/10 and min(1, 0.3v) respectively. Use the original normalization and score an empty prediction as zero. These are study grades. A designated answer can break a tie between two alternatives receiving the same number of votes.

Recompute gains under each of the ten integer cutoffs. Any common nondecreasing function taking zero matches to 0 and ten to 1 gives a convex combination of those results. In the output, `envelope` bounds this choice and `free` also allows arbitrary grades for first-step ties or caps. B and O stay shared across starts. Each endpoint is optimized separately. Do not combine two separately worst levels to bound their paired change.

The second command relaxes uniformity. Share a rule across the panel, within each photo pair, within the four prompts targeting one image, or only within one displayed request. P and Q and all four arms always share that request's rule. A group can choose its own most adverse cutoff. On 7B, even the last option with flags free leaves at most −19 signed units at P, at least +2 at Q and an increase of at least 36. The corresponding 3B increase is at least 27, but the two signs need not persist. These are retrospective sensitivity checks on fixed data.

For a fresh local export from the same set of photo and receipt runs, first complete the grid regrading above and then use the same output directory. The optional equality check on the first command compares the new vote records and their grid digests with the included ones.

```sh
python -m rerun.onset_votes --work work --output work/graded-onset --require-identical
python -m analysis.onset_votes --data work/graded-onset
```

## Linking the receipt comparison across starts

Run this example with the analysis dependencies installed. It reads `data/receipts/rktrain3.json.gz` for the original experiment (I) and `data/receipts/oitrain3.json.gz` for the matched execution. The default writes the full report to standard output. To retain the linked anonymous grades and a numerical report, choose fresh filenames in a writable directory.

```sh
mkdir -p work
python -m analysis.onset_results --patterns work/linked.json.gz --output work/summary.json
```

Each request has a physical group, display orientation, prompt number, predicted slot and annotated slot. Only the predicted slot selects grades. The 96 responses include the fixed and native totals at 96 sites and their shared 384-site endpoint. Each of the two directions in a grid covers QR, PR, QX and PX with B, M, C and O in that order. R retains the original vectors. X fills each extra position with a same-image copy from the common core. Both use every position and the assigned weights of their own layout. Q and P differ in when they begin weighting. The experiment retains the original sixteen preview mistakes.

The linked file uses one list per schedule and a common anonymous index `i`, equal to 8 × group + 4 × display + prompt. Within a schedule, an eight-bit grade string lists B,M,C,O at width 96 followed by B,M,C,O at 384. For a forward switch the string must be `00110101`. Knowing that C succeeds at 96 and M succeeds at 384 leaves the other six grades undetermined. No switch combines different executions.

- In the report, `fixed.score.history.switches` summarizes the 55 requests selected by parsed amounts in I. To recover their indices, filter the original fixed-total amount rows for 0011 at 96 and 0101 at 384 in B, M, C, O order. `common` retains all 149 gains shared across widths in I. The literal analysis reuses these exact cohorts. `current_exact` counts requests agreeing with I on all eight QR grades under the specified grading rule. `joint_forward` counts switches appearing in both QR and PR. The conditional rate is undefined if QR has no forward switches in the cohort.
- In each path and grade, `results` gives full-panel gain and switch counts and the four-by-four counts on common gains. `comparisons` links these outcomes, including eligibility changes. Count the two switch directions separately. W is twice their signed difference in units before dividing by 1,488. S also includes other moves on common gains and E gives the remaining contribution to the full change in H.
- `contrasts` uses Q minus P on R and, for the last entry, subtracts the same difference on X. `bounds` are signed counts. Convert them to points by multiplying by 100/1,488. The eight nominal intervals share 100,000 draws of 186 pairs with replacement, using PCG64 seed 261398. Use the same 95,000th ordered maximum and sample standard deviations across the draws as in the 24-term family above. The historical selection and repeated inputs rule out interpreting them as independent confirmation. On any-step ties and caps, the new run allows free grades while maintaining native B and O identities. I recorded only first-step ties and caps.

### What happened to switches that disappeared?

Run `python -m analysis.onset_changes` on the same two grade files. The `original` rows select the switches by amount in I, 55 at fixed total and 37 at native totals. These sets stay fixed when grading by string. The `all` rows include all 1,488 requests.

A loss means QR has 0011 then 0101 and PR does not, in B, M, C, O order. In PR first test whether both gains survive, then whether C at 96 sites and M at 384 still succeed. If so, only new successes can break the pattern. Count them as M at 96 only, C at 384 only, or both. No judging of answer quality beyond the indicated binary grade enters this partition.

Let L count all losses and A count losses retaining both gains and both winning controls while adding M at 96, C at 384, or both. Each request contributes +1 to `more_added` when it loses the switch in this way, −1 for another loss, and 0 otherwise. A positive lower bound for this sum guarantees a strict majority among the losses. `more_C384` counts only the C-at-384 change on the positive side. Bounds vary all flagged grades at both starts within the paired execution, including whether QR has a forward switch at all. At every native endpoint preserve B and O across the two starts. The analysis uses the same measured records throughout. It was chosen after inspecting the changes.

For the broader question, run `python -m analysis.onset_added`. U counts losses that retain every correct grade. This includes cases where B becomes correct at 96, removing a gain. A requires both gains as well. J adds only the C success at 384 and keeps the other seven grades. These are grade changes, even when the wording of a correct or an incorrect answer changes. The `reverse` rows start with PR forward switches and compare against QR on all requests. Reversing the comparison changes the starting set.

The `share` field gives two attainable numerator and denominator pairs for each type of loss. To minimize its share, construct an outside loss on any request that allows one. On the remaining requests choose no loss where possible. Only forced losses in the category remain. To maximize the share, swap the categories. All repeated logical calls are inside requests. If any completion has no losses, the program returns a null share. The tests check reachability by explicit enumeration and a separate calculation of every possible count pair.

At fixed total by amount, 51 of the 55 original switches recur in QR. Moving from QR to PR loses 31 of these. U counts 26, A counts 24 and J counts 21. In both losses counted by U outside A, B and M become correct at 96. In the full panel A can fall to exactly one half, while U stays above it. The directions compare different sets of requests. No sampling interval applies to these retrospective fractions.

### Rebuild from a local GPU execution

Prepare the 3B reader and receipt inputs in [the inference guide](RERUN.md). Print dependencies with `python -m rerun.jobs oism3 oitrain3`. The commands below assume that the corresponding inference jobs are already present. On a prepared device, run each missing job with `python -m rerun.jobs NAME --run`, completing the development checks before the study panel.

```sh
python -m rerun.onset_check oism3 --work work
python -m rerun.receipt_rates rktrain3 --work work --require-identical
python -m rerun.onset_check oitrain3 --work work --require-identical
python -m analysis.onset_results --grades work/graded/receipts
python -m analysis.onset_changes --grades work/graded/receipts
python -m analysis.onset_added --grades work/graded/receipts
```

The first check compares the independent assembly, batch replay and 192 first-logit controls. For the two study executions the optional equality flags require an exact match of the exported grade records. Use them before interpreting a run as the same 55 requests. Different hardware or arithmetic can change results. The historical-cohort analysis expects the study design and original counts. It can reject changed records. New cohorts require their own identification and interpretation.

## Changing which image gets more sites and weight

Run `python -m analysis.onset_competitors`. Keep the image order and question. For each preview, orient both grids towards the predicted image, so its shares of the sites and assigned total run from one eighth through one half to seven eighths. Relative to row-major order, the center B is 4, M is 5, C is 7, O is 8 and reversed O is 0. Reversing O gives the larger share in both axes to the other image. The diagonals share their outcomes across P and Q. Retain the preview errors.

The two bits in the error table give success of O and of reversed O when B fails. Within the original gains (`any`), group 11 (`also`) succeeds in both directions. Group 10 (`other`) succeeds only in the predicted direction. In group 10, `single` further requires failure at 3 and 1 at both starts. The last restriction (`cross`) also requires failure at 2 and 6 at both starts. The stricter sets are selected using outcomes. None is a routing rule.

On 7B photos, the designated answers give 124 gains in group 10. Of these 22 switch from C alone to M alone, and one in reverse. The signed counts move from −54 to +46. Divide the change by all 1,088 requests for its contribution. The 24 resampled terms use group 10 only, with the full denominator in each of the four panels, the two grades and the three contrasts. The calculations repeat the paired draws with a separate seed of 261399. The family excludes the search over restrictions and rules.

Under a vote rule, raise the lower threshold of a gain to the largest credit received by any excluded reading at either start. Recompute the affected gains, both signs and the difference at each integer cutoff. A convex combination of these cutoff rules gives any anchored nondecreasing rule on the ten matches. Keep a single cutoff over the panel for a common rule. For a separate rule per request, take the extremes within each request first. The free ranges additionally vary tied or capped calls. Each range is for one quantity at a time. The signs can be ambiguous under the strictest restrictions.
