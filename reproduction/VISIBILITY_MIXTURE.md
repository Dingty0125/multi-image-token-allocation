# Changing the mix of questions

Run `python -B -m analysis.visibility_mixture` in this folder. The only inputs are the anonymous [cue judgments](data/visibility/observations.json) and the [original photo grids](EIGHT_CHOICES.md). Run `python -B -m unittest discover -s tests -p 'test_visibility*.py'` for small exhaustive examples, the stored-data regression and the related checks.

This is a post hoc fixed-record analysis. We saw the dependence of the QQ lead on the clause polarity and the cellwise gain signs before calculating the fractional and utility bounds. The [original filter and 15 comparisons](VISIBILITY.md) remain unchanged. This extension does not introduce a statistical test.

## Reading the signs

There are eight cells, one for each combination of four panels and two clause polarities. Within a cell give every retained request equal weight. The reference remains 111 correcting 000. Compare 100 and 101 separately with 001.

Here signs run **candidate minus 001**, the reverse of the earlier tables. `aligned` reports three counts on cues that passed both inspections with grades as recorded. The counts are g for ordinary corrections, h for the difference in all hits, and k for the difference in hits on those corrections. A candidate with k > 0 retains more. Each hit on a correction counts a times, so the score difference is h + (a − 1)k. Triple value corresponds to a = 3.

## Admissible changes

Restore any subset of the excluded cues. Always restore the two display orders and both polarities of a cue together. Keep assignments fixed. Free any combination of marked grades and recount corrections. Within a request enumerate joint outcomes for 000, 111, 001 and the candidate. The same grade determines eligibility wherever used. Different displays and polarities are different reader calls.

For each polarity, sum both display orders per cue. An excluded cue has an extra option to contribute (0, 0, 0). At any partial sum k retain the minimum h, minimum g and maximum g as three separate extrema. The next cue has the same possible additions for all histories, so these extrema suffice by induction. Each final `frontier` row contains k, min h, min g, max g in this order. The tuple of extrema need not be jointly realizable.

All minimum g values are positive. For a fixed k the least k/g uses max g for positive k and min g for negative k. Minimize over k. Separately intersect all inequalities min h + (a − 1)k ≥ 0 with a ≥ 1. The field `prices` is null for an empty set. A null upper endpoint means no finite upper limit. The minimum triple score uses the same joint k and h. The price describes when a candidate weakly beats 001 in this utility, a pairwise comparison.

## Allowable mixtures

Give each cell any nonnegative weight, with positive weight somewhere. Ratios of the weighted sums of k and g are weighted averages of the cell fractions with weights proportional to cell weight times g. The smallest fraction over mixtures is the smallest of the cell minima. The common price interval is the intersection across cells. A failure can be exposed by putting all weight on that cell. Any single-cell extremizer extends to both polarities by applying the same cue decisions and any permitted grades to the other polarity. Never add different cells' worst cases to infer a sharp bound for a specified blend.

The minimum is 1/37 for 101 and −5/41 for 100. For 101 the binding cell is U with a presence clause. It allows k = 1 and h = −11, requiring a ≥ 12 for uniform weak preference. Larger a gives a strict lead. For 100, Single without the object already gives h = −18 and k = −1 with the aligned grades as recorded. No common price works. At the original pooled grades 111 itself overtakes 101 above 308/45. These comparisons give no optimality claim among all readers.

The result allows shifts among these cells only. Arbitrary per-question weights, altered labels, removal of mandatory cues and future samples lie outside it. The visibility judgments are from two passes of the same model family.
