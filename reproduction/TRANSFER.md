# What an own-question score implies about transfer

An answer can be good under the original question and bad when the reader inherits another question's page choice. This audit asks whether the first score, together with the benchmark and a fixed menu of responses, already constrains the second. Use the [arrival experiment](ARRIVALS.md) for measured policy contrasts. The bounds here are conditional on its recorded answer table. Their endpoints are attainable with full hindsight under the specified assignment rules. They are not confidence intervals or new model scores.

## From local scores to an exact range

One gallery displays an ordered collection of pages with n distinct questions. Only n ≥ 2 contributes. Each input i has a finite list of possible actions t, one for each favored page. Its credit is g(i,t). For localization this is the fraction of i's original annotation records naming t. For answer transfer this is the mean grade of the actual question's response when favoring t, averaged across any duplicate references. The physical reader has 384 visual positions and the same allocation and ranking conventions as the corresponding measured cell.

Use one choice distribution per displayed input. It cannot vary with which recipient will borrow the choice. Different displayed orders can receive different choices. Let w(i) be the normalized weight of that input. All questions within a gallery have the same weight. The supplier i choosing t contributes the following three amounts to the own score C, the different-question score O and uniform-slot baseline Z.

    c(i,t) = w(i) g(i,t)
    o(i,t) = w(i) [sum over j different from i in the gallery of g(j,t)] / (n−1)
    z(i)   = w(i) [mean of g(i,s) over slots s]

Average these amounts over each distribution and sum over inputs. The expression for O follows by exchanging the finite sums over suppliers and recipients. Equal within-gallery weights are essential. If C > Z, then O retains more than half the improvement over Z precisely when J = 2O − C − Z is positive. Define J₀ = 2O − C for comparison without a uniform baseline.

For the four controlled questions also compute H − M, the score difference between the same-source and mixed pairings. Each pair uses either supplier fairly. The own terms cancel. The supplier contributes half its weight times the difference between its same-source partner's grade and the average grade of its two opposite-source partners under that slot. Display averaging is already in w.

Write D for any of these diagnostics. Each action supplies one weighted point (c,d). The possible pairs (C,D) are exactly the sum of the convex hulls of the individual point sets. Each policy supplies convex weights, and any convex weights in those hulls are a policy on this fixed table. Correlation between individual random draws does not matter for these expectations. Even an assignment tailored to the grades is allowed. An upper bound on every policy in this class applies to a more restricted chooser. Failure to guarantee a sign only demonstrates a limitation of the stated conditions.

For a lower boundary take the smallest d at each c and form the lower convex chain of each set. Merge the edges of all chains in increasing slope order, starting from the sum of their left endpoints. A linear objective d − λc favors the left point until the edge slope reaches λ, then both endpoints, then the right one. At each λ, summing the independent minima proves the supporting line for the full chain. Equal slopes can be traversed in any order. Interpolating along the current edge yields any feasible C on the boundary, with at most one input mixing two slots. Reversing the sign of d gives the upper boundary. A vertical set contributes its least or greatest d. A singleton sum needs no edge.

At a score floor f, every λ ≥ 0 gives the lower bound

    D ≥ λ f + sum over i of min_t [d(i,t) − λ c(i,t)].

If an unconstrained minimum lies above the floor in C, take λ = 0. Otherwise the minimum is on C = f, using the slope of a supporting segment there. For an equality constraint use any supporting slope, including negative ones. The implementation checks each proposed supporting line against every original candidate. It reports the largest C admitting D ≤ 0 by finding the rightmost point on the lower chain at or below zero. At an interior right crossing a strictly positive slope certifies that larger C cannot qualify. Negate d to find the last C allowing D ≥ 0. Empty cases remain explicit. Thresholds are not rounded for decisions.

The [geometry](analysis/transfer_frontier.py) is a direct planar convex sum, related to [linear multiple choice knapsack](https://doi.org/10.1287/opre.28.6.1412) and the [convex polygon edge merge](https://doc.cgal.org/latest/Minkowski_sum_2/index.html). All arithmetic is rational on the underlying recorded binary64 scores and integer counts. The [table builder](analysis/transfer_data.py) retains each original grade when averaging references. The [analysis](analysis/transfer_bounds.py) records the chosen slots, any mixture, both scores, the supporting slope and the unrounded endpoints. Every single-cell optimization can use a different policy. It need only meet a mean score, with no individual-document floor.

## What page agreement alone tells us

For distinct inputs drawn without replacement within a gallery, let p be the probability that independent reference labels agree. Draw galleries using their analysis weights. On the supplier, replace one draw of its label by the chosen slot. The event of agreement with the recipient can change only on a mismatch, whose probability is 1−C. Therefore |O−p| ≤ 1−C, even for conflicting labels. At a floor C ≥ f,

    2p − 2 + f ≤ 2O − C ≤ 2p + 2 − 3f.

Subtract Z to obtain limits for J. The cheap limits can decide a direction without solving for an optimum. They need not be sharp.

For example, take fifteen equally weighted two-page galleries each with eleven single-label questions. Panel A contains ten unanimous galleries and five with label counts 6 and 5. Panel B has counts 10 and 1 in each gallery. Both have p = 9/11 and Z = 1/2. Starting at perfect C, an error on an input with same-label partner fraction a changes J by (3 − 4a)/165. With a budget of 33 errors, the smallest J uses 33 unanimous inputs in A or 33 majority inputs in B. These provide the minima for both C = 0.80 and C ≥ 0.80. The values are −7/110 and +9/550. The difference arises even with deterministic choices and identical aggregate agreement. These are constructed mathematical examples.

## Which questions enter

For MP-DocVQA use the same identifier and page-byte components as in the arrival experiment. Start with equal weight per connected component. Divide its weight by the number of distinct displayed inputs including singleton galleries, then condition on the gallery having at least two inputs. The long panel consists of all validation rows with 4 to 20 pages in the corresponding 396 components. That panel is an annotation study only. The comparison by equal eligible gallery is separate. A labeled slot counts even if the same image bytes recur. In the sensitivity check drop every long component that contains an ordered display with repeated page bytes.

The external collection is the [pinned MMLongBench-Doc annotation release](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/tree/2ff6aa9237fc777b6627dc57a486e9225ac5fb86). It supplies a file under the train split. No fitting, document rendering or inference uses this file. Use document filename and exact question bytes for grouping, and treat each evidence list as a set. A retained question has one page in every record and the same index across those records. Also check fractional credit for discordant single labels. Give equal weight to files with at least two retained questions. In a separate sensitivity omit whole documents containing an index zero or a repeated entry within a list.

For an external file use one slot per page identifier mentioned by retained labels. Add one action of zero credit for every question to allow any unmentioned page. If every actual page was mentioned, the extra slot is a relaxation. Every genuine unmentioned slot, if any, is equivalent for this localization measure. We report results both ways. The calculation uses only equality of identifiers. It cannot verify whether the annotated evidence is unique or whether a page is readable. No uniform-page reference is imputed for these files. A negative upper bound on J₀ excludes majority retention over any nonnegative reference below C.

The collection procedures differ. [Tito et al., Sec. 3.1](https://arxiv.org/pdf/2212.05935#page=3) expanded questions on single pages to a larger surrounding document. [Ma et al., Sec. 3.2](https://arxiv.org/html/2407.01523v2) sought variety in evidence locations. Domain, document length, task and annotation differences all remain. The comparison has no causal interpretation across datasets.

## Reproduction

From this directory choose one run at a time. `labels` reads only the anonymized counts and slot lists. Each of the other commands requires the corresponding complete selector and reader tables. The triple and window analyses are separate from the annotation results and require all three readers in their respective panels. The [common-selector analysis](COMMON.md) adds simultaneous restrictions across settings.

```sh
python -m analysis.transfer_bounds labels
python -m analysis.transfer_bounds double
python -m analysis.transfer_bounds triple
python -m analysis.transfer_bounds window
```

Each of the four commands gives a `record` digest per witness in that panel. Supply `--record` followed by that digest to reproduce the full action list, any fractional weight and the achieved secondary scores. The lists have one entry per eligible question in file order across displays. Slot indices start at zero. A nonempty extra field contains the input index, alternate slot and probability for that slot. A mixed witness does not rule out deterministic alternatives. The compressed records are also in `data/transfer`. The two artificial examples have separate witness collections. To generate them use `python -m analysis.transfer_examples A` and `python -m analysis.transfer_examples B`. Repeat the same command with `--record` and the corresponding digest for a single witness. The artificial examples do not enter the annotation panel's witness file. Use full-precision recorded floors in all calculations. Rounding a floor to a printed percentage before the computation can change the last decimal of a bound.

To rebuild the annotation table, prepare the MP validation index and the two-page selector job as in the [inference guide](RERUN.md). Obtain `data/train-00000-of-00001.parquet` from the pinned release. The [external metadata](rerun/external_pages.json) include its hash and the digest of the sorted document filenames. No external data file is bundled.

```sh
python -m rerun.transfer_labels --work work --annotations work/mmlongbench-doc.parquet --require-identical
python -m unittest discover -s tests -p 'test_transfer_*.py'
```
