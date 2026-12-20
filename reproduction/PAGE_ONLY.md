# What does another question tell the selector about these pages?

[Question matching](QUESTION_MATCHING.md) uses another observed question to decide which page receives the larger allocation. This can work well when several questions concern one page. A different control has access to the ordered pages alone. We evaluate four such rules and their reverses, using identical ordinary reader calls in every comparison. This is a retrospective comparison on a known cohort.

## Reproduce the measurements

The numerical reconstruction needs the [analysis environment](requirements-analysis.txt). Run from this directory.

```sh
python verify.py --strict
python -m unittest discover -s tests -p 'test_page_*.py'
python -m analysis.page_only
```

The output includes every comparison, joint decision, level, baseline and sensitivity. Scores are fractions. `data/page_only.json.gz` stores the two variation totals and the sorted 3B saliency values on each of 368 pages together with a digest of the ordered parent record. Values are serialized as base64 of 768 big-endian binary32 numbers. The anonymous order discards site coordinates. The visual ranking is needed only for the independent check against the original masks in a fresh regrading. No source image or text is distributed.

## Choose the page

The long preview uses 192 sites per page from a 3B model. The reader always receives the current question. It reads either 336 sites on the preferred page plus 48 on the other, or 384 sites on the preferred page. Its unmodified ordinary attention uses the same two physical outcomes whatever the decision. All three readers use the same decisions. Qwen2.5-VL readers rank their own 768 sites per page by visual saliency. SmolVLM2 uses its 405-site spatial ranking.

The following rules use no questions at selection time. Each selects exactly one direction on an ordered pair of pages. A tie favors the first page. The reverse always selects the opposite direction, including at ties.

| Rule | Preferred page |
|---|---|
| Position | First page |
| Variation | Greater total absolute gray-level difference over adjacent horizontal and vertical pixel pairs |
| Entropy | Greater Shannon entropy of the normalized 3B saliency values, in nats |
| Retained saliency | Greater total normalized 3B saliency over the extra positions kept by the larger allocation |

Variation uses the reader's 672 by 896 centered, padded canvas converted to 8-bit gray. It can pick up scan noise, lines or graphics. The visual statistic averages incoming attention at the last 3B vision block over heads and the four sites of each merge group. Rank by the original scores in descending order, breaking ties by increasing site index. Divide by the sum on the same page. Entropy omits zero terms. Both calculations use double precision with accurate summation. A page's retained-saliency increment is the sum on ranks 49 through 336 or 1 through 384, inclusive, according to the menu. Subtracting the two totals retained across pages cancels the common low allocations, leaving the difference in these increments. Thus the rule maximizes captured normalized 3B saliency among the two assignments. It makes no optimality assertion for other readers or answer grades.

A saliency decision requires a 3B visual pass if those scores are unavailable. Using another question requires another observed input and a preview. Fixed reader length is the matched quantity. Actual cost can differ across rules. Two other references under `balanced` allocate 192 sites per page or 384 per page. The latter uses **768** reader sites, equal in number to a long preview followed by a 384-site read. Its text and execution cost differ.

## Comparisons and inference

Collapse the three repeated inputs after averaging the grades for all their references. This gives 831 distinct inputs in 173 connected components. Only the 813 with another distinct question on the same ordered pages can borrow. These occur in 166 page pairs and 160 components. Use the [component weights](QUESTION_MATCHING.md) with a denominator recomputed on every resample. The 18 singleton page pairs have no borrowed level. The full-panel tables omit it. A page score is the fraction of each distinct input's annotations favoring that direction. An answer score comes from the physical reader responses, independently of the page annotations.

Write z for the first-preferred answer grade minus the second-preferred grade, h for the current first-page decision, b for the first-page fraction of all other question decisions within that pair, and a for the fixed first-page decision. The grades use columns 3 and 4 for 336/48 and 5 and 6 for 384/0, counting from zero in the 17-column archive. Balanced ordinary levels come from columns 0 and 2. The fair coin averages the two grades on this question. For a signed control take aₛ = a or 1 − a. The following expressions are averaged over the eligible inputs.

| Quantity | Expression per input | Interpretation |
|---|---|---|
| T | (h − ½)z | Current gain over the coin |
| R | (b − ½)z | Borrowed gain over the coin |
| D | (a − ½)z | Fixed forward gain over the coin |
| T − sD | (h − aₛ)z | Current minus fixed |
| R − sD | (b − aₛ)z | Borrowed minus fixed |
| 2sD − T | (2aₛ − h − ½)z | Twice the signed fixed gain minus the current gain |

Each reader and menu has 2 shared terms plus 7 for each of the 4 rules. A fourth readout measures page agreement per menu. All 240 columns share a simultaneous 95% calibration, separately for each grade and scoring convention. Resample 173 components intact 10,000 times with seed 261276. Use the maximum absolute centered deviation divided by the bootstrap standard error among nonconstant columns. Repeated columns have no effect on the maximum. Bounds under ties and exhausted caps use each grade's net coefficient exactly once. These are sample sensitivities with no additional sampling protection. The reference scores and preview bits stay fixed in that sensitivity.

To compare with the best of the eight fixed alternatives, take the minimum of the eight gaps. The minimum of their simultaneous lower limits and the minimum of their upper limits enclose that gap on the joint coverage event. In the separate grade sensitivity calculation, the worst gap follows by taking the minimum across the eight adverse endpoints. The minimum across the favorable endpoints provides only an upper bound. The grades that maximize one comparison may conflict with the grades needed to maximize another.

A positive lower limit on R − sD supports a borrowed advantage against that orientation. Require all eight such limits to be positive for an assertion against all alternatives and a positive lower limit on R to describe a gain over a coin. Require the same pattern across every named reader and menu. The corresponding half-gain decision needs positive simultaneous lower limits on both T and 2sD − T. A zero-containing interval leaves the ordering unresolved. Superior scores over these eight policies cannot establish superiority over every question-independent choice. A hindsight decision allowed to vary by pair has access to the reference grades.

## Fresh regrading from the private inputs

Complete [the same-page regrading](QUESTION_MATCHING.md) and keep the locally verified validation shards. Install the pinned [image and Parquet packages](requirements-regrade.txt). The pixel extractor reads only the first two image columns at the selected offsets. The source conversion uses the same EXIF transpose, RGB and white bicubic padding as the visual reader. It verifies 29 files by digest, then compares unsigned neighbor differences computed two ways. The standalone freeze step verifies the ordered page identities, the full 3B masks and the captured normalized saliency in both orientations. It writes numeric inputs and the decision digest into the work directory before those values are joined with answers.

```sh
python -m rerun.page_requests create --work work
python -m rerun.page_pixels --work work
python -m rerun.page_requests verify --work work
python -m rerun.page_features freeze --work work
python -m rerun.page_features bind --work work
python -m analysis.page_only --data work/graded
```

Each existing intermediate must match its reconstruction. The private pixel record contains file and canvas hashes. The compact numerical record retains only the ordered, anonymous measurements and the parent digest. No request record, answer label or detector output is passed to the fixed decision function.
