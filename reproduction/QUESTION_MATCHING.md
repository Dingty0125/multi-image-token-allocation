# How much of the gain survives another question on the same pages?

Keep the reader’s question fixed. Change only the identity of the question whose preview chooses a page. This measures whether matching a particular question helps after holding the ordered pages fixed. Another question on these pages is extra information. It may be unavailable in use. It may also concern the same subject. There is no assumption that an unrelated question chosen from another document would perform equally well.

## Inputs and comparisons

A single 3B model chooses the page with the higher mean log likelihood for the original question. Both choices are saved, from previews of 96 and 192 locations per page. Use page one for an exact tie. The selector sees no annotation. Its chosen side indexes precomputed actions for all three readers. The original number of available locations per page is 768 in each Qwen reader and 405 in SmolVLM2. The question always goes to the reader after the two-page prefix with original coordinates. The page receiving the allocation changes. The wording given to the reader stays fixed.

| Code | Prefix counts on selected / other | Intervention |
|---|---:|---|
| ratio | 336 / 48 | Ordinary attention |
| one | 384 / 0 | Ordinary attention |
| O | 336 / 48 | Split execution, nominal sums 336 / 48 |
| E | 384 / 0 | Split execution with no visual keys on the other side |
| M | 192 / 192 | Nominal sums 336 / 48 |
| C | 336 / 48 | Nominal sums 192 / 192 |
| H | 192 / 192 | Suppress direct visual access to the other page from the first question word onward |

The [physical grid](SCHEMA.md) and the ordinary reads supply one column for each of the two possible orientations in each menu. Ordinary and split executions have their own baselines with 192 locations per page. The additional balanced read at 384 per page spends the same total visual slots as the long preview plus the 384-position read. The shorter preview plus the same read leaves 192 slots unused against this reference. The charges count positions each time they enter the decoder. The differing extra text, checkpoints and execution times are outside these counts.

The 834 records have 831 distinct combinations of question digest and ordered page bytes. The three repeated pairs of inputs have conflicting annotated pages. Average grades over the reference records of each distinct input before any maximization. This keeps all references and prevents the same input from acting as a different question. Preserve the 173 connected components and average distinct inputs within each component, then average components equally. For sensitivity, repeat without merging.

To borrow a preview from a different input, require another distinct question on the same two pages in the same order. There are 813 eligible inputs in 166 page pairs from 160 components. Retain each original component’s eligible fraction and divide the weighted sum by the sum of those fractions. This ratio recomputes its own denominator for every bootstrap draw. A component sampled twice contributes its intact within-component summaries twice. No comparison can treat the second copy as a new partner.

## Common-direction limit

For one ordered pair of pages, let x and y be the grades if the first or second page gets the specified preference. Set z = x − y. Let h be one when the preview selects page one. Use angle brackets to average over the distinct inputs on these pages.

* The actual policy’s mean is P = ⟨y + hz⟩.
* U = max(⟨x⟩, ⟨y⟩) is the best fixed choice in hindsight. A random common orientation with first-page probability p scores p⟨x⟩ + (1−p)⟨y⟩ in expectation, at most U. An orientation whose marginal probability depends on the input is outside this bound.
* F = ⟨max(x,y)⟩ is the upper limit if each input can pick its better orientation. Therefore F − U = min(⟨max(z,0)⟩, ⟨max(−z,0)⟩). This lies between zero and 1/2. The actual surplus P − U is at most that gap. A negative P − U does not furnish a realizable high-scoring alternative.
* A stronger reference uses the best common orientation among the four ordinary 336/48 and 384/0 assignments and the ordinary balanced allocation for these same pages. It uses the same archived calls in all comparisons. Both common-action references rely on hindsight grades.

Maximization precedes averaging over page pairs and components. The two directions of M or H retain the same physical positions. Their common-direction limits concern nominal sums or suppression. No conclusion about every possible mask follows. In particular, the limit on a fixed choice within a menu leaves other rates, rankings and calls outside the comparison.

## What a borrowed choice retains

Let b denote the mean of the first-page choice bits for all other eligible inputs on these pages. A gallery with n inputs and mean first-page choice p gives b = (np − h)/(n − 1). For the matched set of 813 inputs let A, B, C denote the mean grade under the current bit h, the other-question probability b and a fair coin. These symbols denote policies in this calculation only. The choice concerns an entire orientation. There is no interpolation between masks, attention weights or predicted strings.

* T = A − C averages (h − 1/2)z. Reversing the choice gives a gap of 2T.
* Q = A − B averages (h − b)z. Each input contributes n/(n−1) times the term for shuffling within the gallery. On a singleton the borrowing comparison is undefined.
* R = B − C averages (b − 1/2)z. This is the part retained by another question.

Since T = Q + R, a positive T has more than half its gain retained exactly when R > Q. The code checks that T has positive simultaneous lower limit and that the lower limit of R exceeds the upper limit of Q in the **same** family. This condition is sufficient. If it fails, the intervals alone leave the ordering open. The comparison was derived after inspecting the effects. It uses no extra hypothesis family. It is also checked after widening Q to include the other study’s upper endpoint.

## Uncertainty

The first family includes five page contrasts per preview and six for each reader, orientation menu and preview, plus short-minus-long changes in the borrowing gap for each menu and for page matching. This gives 284 comparisons. The other-question effects use eligible inputs and the remaining effects use all 831. F minus U is shared across previews and descriptive. The matched family uses 108 effects, including T, Q, R and the 384/0 minus 336/48 differences in them, for each preview, reader and ordinary or split execution. Use the 284-contrast family for standalone Q inference. Both programs use the same physical cells in all terms of each comparison.

Each family uses 10,000 paired draws of whole components with seed 261274 or 261275 respectively. Simultaneous 95% intervals use the largest absolute centered deviation divided by its bootstrap standard error. Constant columns are excluded from that calibration. Each score and each reserved-answer convention is recalibrated separately. These intervals describe resampling the components with their observed questions. They do not cover the entire retrospective research process. [The grade rule](GALLERY.md) uses the authors’ default and keeps similarities of 0.5.

A separate sensitivity frees a cell with a tied first step or an unfinished generation at the 32-token limit. Each flagged grade can range from zero to one. A reused grade has a single coefficient within a contrast. Grades under different reference records may vary independently, even on a duplicated question. For F minus U the two sign sums above can reach their joint objective maximum at endpoints. At each fixed sign, increasing magnitude cannot lower the smaller sum. For intervals crossing zero, enumerate both endpoint choices. The retained-gain bound conservatively subtracts the separate endpoints, an outer range. None of the flag calculations incorporates sampling uncertainty.

## Reproduction

From this directory, run the archived checks with assertions enabled and NumPy installed.

```sh
python -m analysis.same_pages
python -m analysis.matched_questions
python -m analysis.retained_gain
python -m unittest discover -s tests -p test_same_pages.py
python -m unittest discover -s tests -p test_matched_questions.py
python -m unittest discover -s tests -p test_retained_gain.py
```

For new raw records complete the [native page runs](RERUN.md) with all three readers and the [paired previews](PREVIEW.md), including the aligned archive. Reconstruct from the same raw outputs. If you have already graded the three page runs under the same directory, their existing files must agree.

```sh
python -m rerun.score mppeval3 mppeval7 mppevals --work work
python -m rerun.same_pages --work work
python -m analysis.same_pages --data work/graded
python -m analysis.matched_questions --data work/graded
python -m analysis.retained_gain --data work/graded
```

The additional numerical archive `same_pages.json.gz` stores the checked order digests, within-study row, gallery and input-class indices, both preview slots, page labels for scoring, 17 grade cells per reader, tie and cap flags, changes for the reserved literal and repeated-output differences. The old native grid logs record lengths and exhaustion flags. They do not retain token sequences for independent checks of the final token.
