# One preview for a set of questions on two pages

Can a single decision help enough later questions to justify spending one preview on it? The earlier [exchange](QUESTION_MATCHING.md) changes which question determines the direction, with both orientations already evaluated on the current question. This retrospective comparison fixes one common direction across an entire gallery and charges for the visual positions it takes to choose it.

## Task and prices

A gallery consists of n distinct questions on exactly the same two pages in the same order. Empty predictions and the reserved answer `none` earn zero in the main analysis. Also replay the [alternative convention](GALLERY.md). Each emitted answer is scored against its own original reference list. Three inputs occur twice with conflicting annotated pages. Use one choice per input and average the two grades before comparing policies. The repeated inputs, their row order and any change of emitted strings are recorded in `data/same_pages.json.gz`. In this archive, all three repeated pairs agree on the preview bits and on the emitted strings for the 17 main and three auxiliary physical columns wherever those columns apply.

Shuffle the questions uniformly, independently within each gallery. Report the exact expectation over orders. A question-specific preview ranks the pages by mean log likelihood of that question on each page using the 3B reader. A tie favors the first page. Both the short and long previews see only the designated question and the two images. The reader always answers its own current question. There is no generated dialogue or user history. No annotation, answer, first-question success, later-question text or confidence threshold is needed for the first choice.

For a fixed orientation menu, an oriented read gives the preferred and remaining pages 336/48 or 384/0 visual positions. The baseline B splits 384 equally. W splits 768 equally. The same 3B selector is used with both Qwen readers and with SmolVLM2. The available sites per page are 768 in Qwen and 405 in SmolVLM2. The main reads use ordinary, unweighted generation. The visual charge counts each post-merge position each time it enters a decoder, including repeated appearances.

| Policy | Decision and reads for n ≥ 2 | Total visual charge |
|---|---|---:|
| Share | Preview the first question once at 192 sites per page. Use its preferred page on all questions | 384(n+1) |
| Discard | Keep that same first answer. Use B on the rest | 384(n+1) |
| Widen | W for the first question, B for the rest | 384(n+1) |
| Two short | Preview the first two questions at 96 per page. Answer each with its own choice. Pick one of those choices by fair coin for all remaining questions | 384(n+1) |
| Extra | Use 288/288 for each of the first two questions and B for the rest | 384(n+1) |
| Base | B for every question | 384n |
| Fresh | Preview every question at 192 per page and use that question's choice | 768n |
| Wide | W for every question | 768n |

The first two Extra reads are sensitivities. `split` uses an earlier attention implementation that reuses a shared prefix bank across questions on these pages. It supplies four 576-position comparisons across the two Qwen readers. Charges count the nominal positions in each read, regardless of cache use. `single` supplies two 576-position comparisons from a separate ordinary 3B call for each question. They keep the original B implementation on the remaining questions. Different execution paths may change a decoded string. The auxiliary columns are absent for SmolVLM2. For the descriptive full-input scores on a singleton, Two short uses one long preview and Extra uses W.

Equal visual charges do not guarantee equal FLOPs, memory use or latency. A long preview scores two sequences, while two short previews score four. Each sequence contains the selector template and the question. The cost ledger reports these extra text positions separately. It does not charge text, image preprocessing, generation or the relative costs of different checkpoints to the visual budget.

## Calculation

Write x and y for each question's grades when the first and second page respectively get the preference. Let h be one if its long preview favors page one, and s the equivalent short bit. Angle brackets denote a mean over the distinct questions in this gallery. Then

* Share scores ⟨y⟩ + ⟨h⟩⟨x − y⟩. The mean lies between the two common orientation scores, even though either one may be better than a balanced read. This is the expected shuffle score from the original exchange calculation.
* Fresh scores ⟨y + h(x − y)⟩. Fresh minus Share is the within-gallery covariance of h and x − y, with divisor n.
* Discard scores B + (Fresh − B)/n and Widen scores B + (W − B)/n, using B and W here for gallery means. Share minus Discard includes the effect of giving the later questions a skewed allocation in place of B. For n ≥ 2 it equals (n−1)/n × (borrowed score − B).
* For Two short, request i has probability 2/n of using its own decision. Otherwise the decision is uniformly from the other n−1 short bits. We also enumerate ordered choices of the first two questions and both coin outcomes.
* For Extra the upgrade weight is 2/n. Using the gallery-specific weight before aggregation matters because n varies by gallery.

For any policy that must leave all but k of the **B grades** unchanged, an upper bound is the average after setting the k smallest grades to one. Denote it by Jₖ. An exchange argument proves the bound. If a larger grade is replaced while a smaller one is left untouched, moving that replacement to the smaller grade cannot reduce the total. Continue until the k smallest have been replaced. Take k = 1 and 2, capped at n. Widen and Discard cannot beat J₁. Extra cannot beat J₂. An abstract oracle can realize the bound by setting arbitrary grades. A physical reader might be unable to realize it. Any policy allowed to change more baseline grades lies outside the restriction, even if it spends its entire extra allowance on one question.

## Inference and sensitivity

There are 813 distinct eligible inputs in 166 repeated galleries from 160 of the 173 connected components. Within a component divide each gallery size by the total number of distinct inputs in that component including singletons. Sum the weighted effects on eligible galleries only. Divide by the sum of their weights. Pair all readers, orders and policies in 10,000 bootstrap draws of 173 whole components using seed 261277. Recalculate the denominator for each draw. The score target is the equal-component distribution conditioned on having another question. The resource ledger also gives raw totals over the 813 inputs. The two weighting conventions differ.

For each scoring rule, the simultaneous family consists of all six choices of reader and orientation menu compared against Discard, Widen, Two short, B, Fresh, W, J₁ and J₂, plus the six Extra comparisons. Values are Share minus comparator. The critical value is the 95th percentile of the largest absolute centered deviation in units of bootstrap standard error, excluding constant columns. An unresolved direction is inconclusive. The family does not cover the preceding research choices. A different significance decision across readers does not test a difference between readers.

Independently, let each first-step tie or true cap receive any grade in [0,1], keeping preview bits fixed. Combine repeated coefficients on the same action before taking endpoints. For Jₖ sort the lower and upper baseline grades separately and reverse those limits when subtracting. Different executions and separate records of a repeated input can vary independently. Length 32 can include a final stop. Use the logged cap flags, which cannot always be rechecked against final token IDs in the older archives. These are conservative sample sensitivity bounds with no resampling protection. Bounds on the expected policy score average over order. The minimum and maximum over which question is seen first are separate descriptions.

## What changes with cache accounting?

Assume a fixed visual prefix can be computed once and reused at no additional **visual prefill** charge for every question on those pages. Share could then spend 384 on the two individual preview pages plus 384 on the common reader prefix. W on every request would spend 768 once. B on every request would spend 384 once. These charges reuse only exact prefixes within a fixed layout. Moving between B and W, exchanging orientations, or using a different checkpoint or prompt can require another prefix. Text attention still reads the cached keys at later steps.

The [ordinary answer path](rerun/programs/native_pairs_pack.py) places the question after the retained visual positions and uses one fixed ordered mask per orientation. In the separate [cached control](rerun/programs/retained_bank.py), the code checks exact equality of the prefix input embeddings and positions for each of the five 384-site masks when reusing that bank. W is a separate ordinary read. All scores in this comparison come from the original executions, with no new cache implementation or performance measurement. The conditional comparison with W illustrates an accounting assumption.

## Reproduce

Run the following from this directory with [analysis dependencies](requirements-analysis.txt). The JSON gives all effects, limits, input counts, charge ledgers, first-choice ranges, and the contributions by gallery size. Values use the unit interval before taking differences.

~~~sh
python verify.py --strict
python -m unittest discover -s tests -p test_bundle_policy.py
python -m analysis.bundle_share
~~~

For a new GPU rerun, first reconstruct the [same-page records](QUESTION_MATCHING.md), both matched width panels and the [reserved-answer check](GALLERY.md), including their ordered index and the separate execution panel. Then rebuild the auxiliary grade links from those logs and re-run the analysis.

~~~sh
python -m rerun.bundle_checks --work work
python -m analysis.bundle_share --data work/graded
~~~

The compact file `data/bundle_checks.json.gz` records input digests, auxiliary regrading exceptions, changes of string for repeated inputs and the saved sizes of the five-mask control bank. Those sizes are for the control bank as a whole. They do not estimate the memory cost of Share.
