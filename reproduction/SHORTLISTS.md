# Can labels alone constrain the transfer of a retrieval result?

With several questions on the same ordered pages, would a list retrieved for one question hit the page labeled for another? The analysis uses a single designated page per reference, even if there are several reference records for an identical input. It says nothing about whether a reader can answer the question or whether **all** relevant pages for a multi-page task are present.

## Run two examples

From this directory use Python 3.11 or 3.12 with assertions enabled. This part uses only the standard library.

```sh
python -m analysis.shortlists example/focused.json --k 2 --floor 4/5 --witnesses
python -m analysis.shortlists example/spread.json --k 2 --floor 4/5 --witnesses
```

Each example has four pages and four questions. Each shortlist has two distinct pages. C is the mean hit rate on a list retrieved for its own question. O tests the list on a uniformly sampled different question about the same ordered pages. Z is the expected hit rate for a uniform size-two list. Here Z = 1/2. Both examples require C ≥ 4/5.

* [All questions point to page zero](example/focused.json). Then O = C. The worst O is 4/5 and the worst J = 2O − C − Z is 3/10.
* [One question per page](example/spread.json). Each list hits exactly two of the four references. If it hits its own, only one other question can benefit. Hence O = (2−C)/3. The best O is 2/5 and the best J is −1/2.

The same own requirement and the same number of pages force opposite conclusions in these synthetic examples. Both comparisons are conditional on the given references, uniform other-question sampling and the specified list width.

## Use another file

Supply a JSON list of displays with these fields.

| Field | Format |
|---|---|
| group | A string or integer identifying a component |
| pages | A positive number of physical pages, including pages with no credited hit |
| labels | One list per distinct displayed question, each with one zero-based page ID per reference record. Use null for an invalid designation. |
| denominator | Optional component size in distinct input rows, possibly larger than the total provided for this component |
| rankings | Optional ordered permutation of the physical page IDs for each question. Provide for every display or none. |

Give each component equal weight before conditioning. Divide its initial weight by its size, including questions in singleton displays. Omit displays with fewer than two distinct questions and renormalize once. No grouping of questions across different page orders is allowed. A null reference never gives credit, including to a uniform list. To remove invalid references or entire files instead, construct a different input. All questions use exactly min(k, pages) slots. A list covering the whole display is allowed.

The output contains the uniform value, feasible own range, the count of saturated inputs and any observed scores. The lower and upper bounds for O, O−Z and J are stored at the `specified` floor, and also at `observed` when a ranking is provided. Each bound uses **at least** the given C, allowing different attaining policies. A null bound means the requested floor is infeasible. If C > Z, then J > 0 means that the borrowed increment exceeds half the own increment. A nonpositive J need not mean that borrowing hurts.

For signed diagnostics, `lower.last` gives the highest own score still allowing the diagnostic to be nonpositive. The upper version tests whether the diagnostic can be nonnegative. If the exceptional direction is impossible throughout the feasible range, the corresponding last value is null and the global bound is supplied. Read the unrounded fractions for strict comparisons. With `--witnesses`, the assignment key identifies an ordered array of lists for eligible inputs. An optional mixed row specifies two lists and the probability of the alternate. A witness can use all annotations to establish feasibility. It is not an input-only retrieval model.

## Why the calculation works

For supplier i let cᵢₜ be the fraction of its references designating page t. Let oᵢₜ be the mean of that fraction over the other questions in the same display. For a list L the own and borrowed contributions are the sums over t in L of cᵢₜ and oᵢₜ times the supplier weight. These contributions add because each reference names at most one physical page. A uniform list of size k on m pages includes each page with probability k/m. Its expected own contribution uses the same factor times the fraction of valid labels.

Only the smallest and largest borrowed contributions at a given own score are needed for linear bounds on randomized lists. The [program](analysis/shortlists.py) processes positive own-credit pages one at a time. At each attainable pair of number taken and total reference hits, keep the best value and a set realizing it. A retained set either skips the next page or adds it. These two cases exhaust the possibilities by induction. Complete with the required number of zero-own pages by taking them in increasing or decreasing order of other-question credit. The remaining slope calculation is the one in the [single-page analysis](TRANSFER.md). Sorting the slopes of the per-input convex boundaries is sufficient because probabilities may mix the lists of a question. At any required total own value, a point on the boundary can be obtained by traversing these edges in order and interpolating within at most one edge. This takes at most one mixture, even under ties.

For an independent bound, choose a nonnegative price λ on the own floor and sign the target as a minimization. On each row subtract λ times the own coefficients from the signed per-page coefficients. Sum the smallest k adjusted costs, apply weights, add the signed constant and add λ times the own floor. Every feasible policy has signed cost at least that large. The code verifies this inequality at equality with each optimizing witness, along with feasibility and a zero product of price and slack. It also verifies slopes for the sign thresholds. All certificates use rational arithmetic.

## Whole-document comparison

For the [physical page populations](DOCUMENTS.md), run the following after installing the analysis dependencies. The first command checks widths one through five including ties at the selection boundary. It uses the full physical rankings and repeats the external calculation after dropping files with any invalid designated page. It reads only the archived page likelihoods and labels. It adds no new model queries or sampling decisions.

```sh
python -m analysis.shortlist_series
python -m unittest discover -s tests -p test_shortlists.py
```

The 80 percent requirement is hypothetical. The other requirement is specific to each depth and population. The selected lists are nested for the measured rankings. Bounds found separately at each depth need not correspond to a single nested policy. No choice of retrieval width is optimized for answer quality.
