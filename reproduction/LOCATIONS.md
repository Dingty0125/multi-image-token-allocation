# Does it matter who supplies the selected positions?

Use the same four questions and two page orders as the [119 constructed displays](ARRIVALS.md). Both Qwen readers get each original question in a fresh prompt. The long and short page decisions are the unfiltered recorded 3B choices at 384 and 192 preview positions. Varying the split of a 384-position answer between the pages and varying the order within each page are separate operations.

## One table per display and reader

Each page supplies 768 post-projector feature rows. For each of four user prompts, apply the [RI-Prune scoring equations](https://arxiv.org/html/2611.06047) as follows.

1. Partition each page into 16 consecutive groups of 48 and average the original rows of each group. Normalize the resulting prototypes and each feature for cosine comparisons.
2. Use the maximum cosine to the uncontextualized embeddings of the exact user text, including the task instruction. Exclude wrappers, image markers and the assistant prefix. Token order and multiplicity drop out of this maximum. The decoder still sees the ordered question.
3. Use the largest cosine to a prototype of the other page. On the same page, assign each row to its closest prototype by cosine, breaking ties by index. Multiply the nonnegative part of this similarity by log(768 / number assigned to that prototype).
4. Standardize each component over all 1,536 rows, dividing by its population standard deviation plus 0.000001. Sum with unit coefficients. Rank per page by descending FP32 score and increasing index. Apply quotas and restore original order.

Collect 192/192, 336/48 and 48/336 masks for each set of priorities and for the fixed saliency baseline. The asymmetric version is a controlled extension of the ranking rule. This yields 15 masks per question and 14,280 physical answers per reader. The saliency subset of 2,856 answers replays the [arrival experiment](ARRIVALS.md). Verify each original trace including output identities and margins. No page annotation, reference answer, previous question text or selector output enters this ranking and generation procedure. Combine recorded page choices with grades only after collection.

## Cost and assignment

Partition 0,1,2,3 into 01|23 (H), 02|13 (M1) or 03|12 (M2). Keep request indices in both display orders. M averages M1 and M2. In a pair the first question, chosen uniformly, is the supplier. Integrate the two fair coins exactly. A shared page choice uses the supplier's long decision and a shared ranking uses its list of priorities. The paired R11 uses the same supplier for both. The reader text is always that of the recipient.

| Policy | Page split | Ranking | Previews | RI lists | Visual positions |
|---|---|---|---:|---:|---:|
| B | Equal | Saliency | 0 | 0 | 1,536 |
| Own | Equal | Own | 0 | 4 | 1,536 |
| E | Equal | Shared | 0 | 2 | 1,536 |
| S | Shared | Saliency | 2 long | 0 | 2,304 |
| R00 | Own long | Own | 4 long | 4 | 3,072 |
| R10 | Shared | Own | 2 long | 4 | 2,304 |
| R01 | Own long | Shared | 4 long | 2 | 3,072 |
| R11 | Shared | Shared | 2 long | 2 | 2,304 |
| Short-RI | Own short | Own | 4 short | 4 | 2,304 |

The ledger is per four requests and one display. Count selector and reader visual input appearances, including repeats. Every answer uses a full image encoding upstream. Two independent page likelihood rows are required per preview. Selector text, answer text, generated lengths and rank computations are reported separately. The number of positions does not determine throughput. Short in the location analysis means Short-RI. The preceding arrival comparison instead uses saliency with the short decision.

## What changes

Let D be H minus M under a given policy. The fixed rules have D=0. The four crossed policies define two signed contributions, averaging each decision's marginal effects over the two orders of introducing sharing.

    Page = (D10 + D11 − D01)/2
    Rank = (D01 + D11 − D10)/2
    Page + Rank = D11
    Page − Rank = D10 − D01

The split assigns half the interaction D11−D10−D01 to each term. Independently sampling a page supplier and a ranking supplier would instead yield (D10+D01+D11)/2. This follows by averaging the four equally probable combinations of own and partner decisions for each recipient. The difference from coupled supply is half the interaction. These are signed policy contrasts. A larger contribution can coexist with two negative effects.

For each recipient compare the call using its same-source partner with the two calls using the other-source partners. With 238 displays this gives 1,904 comparisons per policy and reader. Own calls cancel, so D is half the average score change across those comparisons. Twice its absolute value is bounded by the average absolute change, then by the fraction with different grades, different strings and different physical masks, respectively. Average scores over the two display orders before measuring dispersion across the three matchings. A matched unit can have an H−M difference of zero and still differ between M1 and M2.

The primary within-page contrast is D for E. The primary attribution contrast is D10−D01. The [24 contrasts per reader](analysis/location_policy.py) form one simultaneous family of 48. Use a common set of 10,000 draws with replacement of 119 intact pairs, seed 261285. Use the 95th percentile of the largest absolute standardized deviation over columns with bootstrap standard deviation above 1e−12. No direction is assigned to a constant column. Recalibrate for each grading convention, taking default ANLS as primary. A reversal requires simultaneous support for the H−M difference and opposite signs against the same rival within one reader, consistent with that difference. The mixed endpoint is an average. This rule alone cannot establish a reversal in each individual mixed partition.

For the sensitivity ranges, first combine coefficients referring to exactly the same recipient and physical mask. Free the grade of a capped or first-step tied call over [0,1]. Repeat with ties at any step. These are pointwise perturbations. Distinct strings and distinct masks may produce equal scores.

## Rebuild

From this directory with NumPy, keep assertions enabled and choose new output names.

~~~sh
python -m unittest discover -s tests -p 'test_location*.py'
python -m analysis.location_results --out locations.json
~~~

The compressed graded inputs store per-display mask bitsets, anonymized equality labels and per-call grades and flags. They bind both the original selector and reader records by digest. In each metric, inspect `readers` for levels, dispersion and mask changes, and `inference` for the 48 estimates, simultaneous limits and decisions. In policy keys the R prefix is omitted. Results are on the unit scale.

For fresh inference prepare the paired selector and both Qwen reader jobs through the [arrival workflow](ARRIVALS.md) in the same private work directory. Preview the plan first. Add `--run` only to job commands when executing. Check both development reports before running either full reader.

~~~sh
python -m rerun.jobs plsm3 plsm7
python -m rerun.locations plsm3 plsm7
python -m rerun.jobs pleval3 pleval7
python -m rerun.locations pleval3 pleval7
python -m analysis.location_results --data work/graded --out rebuilt-locations.json
~~~

Development binds four unscored prompts to both orders of a two-page display, replays every mask in reverse call order, compares the dense manual and official processor routes, and checks an independent FP64 ranking. Inspect any assignment change, cutoff change, score drift above 0.001, component drift above 0.0001 or changed dense token sequence. The experiment retains the FP32 priorities. Raw texts and generations stay in the private inference directory.

