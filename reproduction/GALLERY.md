# Does this particular question determine the useful assignment?

The [original two-page comparison](DOCUMENT_MIX.md) records both assignments on every request. Swapping their order measures which assignment wins. It can give the preview a large lead even if every question about the same two pages would have received the same assignment. This analysis uses the same responses to ask what changes when the preview choice comes from another question on those pages. It is retrospective. No selector or reader is retrained.

## Within a pair of pages

Keep the pages in their original order. Write x for the grade when the first page uses saliency and the second spatial coverage, and y for the reverse. For page accuracy, x and y indicate whether the corresponding page was annotated. Let h = 1 when the short preview selects the first page and 0 otherwise. Write p for the mean of h on these pages, including the current record. All differences below can be recovered without generating more answers.

* The grade of the predicted assignment is y + h(x − y).
* Its gain over a fair coin is (h − 1/2)(x − y). The gain over the opposite assignment is twice this number.
* Randomly permuting the choices among these records while keeping their counts gives mean gain (p − 1/2)(x − y) over a coin for each record. This across-gallery term uses the current record through p.
* The within-gallery difference is (h − p)(x − y). It vanishes for a page pair with a constant choice. The sum of the two terms equals the gain over a coin.

For c first-page choices and n records, the attainable minimum and maximum use the c smallest and largest differences x − y. The code enumerates every such subset to confirm both endpoints and their mean. The extrema use answer grades in hindsight and cannot be implemented by the preview at inference.

For a second calculation, merge repeated inputs before taking the means. Average the grades of all reference records for the same ordered pages and question. This preserves contradictory labels without presenting a duplicate question as a different input. For n > 1 distinct inputs, choosing the preview of a uniformly selected other input gives probability (np − h)/(n − 1) of assigning saliency to page one. Its gap from the actual preview equals n/(n − 1) times the within term. In a one-input gallery, use a fair coin for the full-panel comparison only. Report that contribution separately. The conditional summary divides the contribution of eligible page pairs by their total weight. It is descriptive.

The control uses other questions and their choices. These may be unavailable at inference. No permutation test, exchangeability assumption, timing advantage or equivalence claim follows. A correct page choice can leave answer quality unchanged.

## Paired estimates

On the 834 original records, average within connected component and then over the 173 components. Repeat with one vote per distinct input within component for the 831-input analysis. Compare page accuracy and the two answer grades at each of two widths. For each readout report the fair-coin gain, across and within terms on original records, and the other-input gap with singleton fallback on distinct inputs. These 20 contrasts share 10,000 whole-component bootstrap draws, seed 261273, in a separate exploratory family of simultaneous 95% intervals. Other estimates are descriptive. Within each comparison combine the coefficients of repeated terms before widening flagged answer grades to the unit interval. Flags cover ties at the first step and exhausted generations that did not emit a stop token. The choices and page labels remain fixed.

## Reserved word check

The default string rule in the [dataset authors’ evaluator](https://github.com/rubenpt91/MP-DocVQA-Framework/blob/master/metrics.py) lowercases and trims each string. It assigns zero to an empty prediction and to the literal `none`, even when the latter appears among the references. Both grades use this convention. For other predictions, ANLS keeps the largest similarity at or above 0.5 across references. Each similarity is one minus Levenshtein distance divided by the longer string length. Exact agreement requires equality to a reference. The evaluator file checked has Git blob ID `3c6139e6e7f0b2ebc203fa7dbe0dc559dc37fb97`. The alternative treats the literal `none` as ordinary text, with the other rules unchanged. These scores are sensitivity checks for the recorded subset.

The `reserved.json.gz` file gives the original order digests, the physical column order, counts and sparse changes for the two-page mixed ranking reads and the [single-request controls](PREVIEW.md), including the earlier controls paired to the latter. A change is a zero-based row number, a zero-based physical column, a new ANLS and a new exact grade. The original grades at these cells are both zero. No answer text or page identifier is needed for replay. Canonical digests use SHA-256 on compact UTF-8 JSON with sorted keys and ASCII escapes. The alternative is applied in memory to fresh copies. The code repeats each original 15-contrast and 16-contrast family with the same seeds and recomputes the 20 exploratory terms. The adjustment covers only these panels.

## Commands

Use the stored numerical arrays with Python and NumPy from this package. Keep assertions enabled.

```sh
python -m analysis.gallery_choices
python -m analysis.reserved
python -m unittest discover -s tests -p test_reserved.py
```

To regrade new raw records, follow the single-request and [mixed ranking](DOCUMENT_MIX.md) procedures through creation and verification of their graded arrays. The local implementation uses its original distance routine. The sensitivity analysis has no external evaluator dependency.

```sh
python -m rerun.reserved --work work
python -m analysis.gallery_choices --data work/graded
python -m analysis.reserved --data work/graded
```
