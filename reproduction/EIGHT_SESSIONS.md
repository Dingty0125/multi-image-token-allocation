# Eight two-question sessions per display

This page gives a finite, regular realization of the [ordered-type experiment](ORDER.md) and its limits. It uses the 119 fixed constructed sets with both display orders, six response cells and the recorded scores. The first question determines the visual allocation for both answers. Every answer still reads its own question. No past generated answer enters the next prompt. This is an outcome-selected counterexample to invariance.

## Run offline

With the [analysis dependencies](requirements-analysis.txt) installed, run from this directory.

```sh
python -m analysis.order_small --out short.json --certificates short-proofs.json.gz
python -m analysis.order_branches
python -m analysis.order_review --out checks.json --certificates price-checks.json.gz
```

The [session lists](data/order-short.json) use zero-based question indices in the order of the anonymous window files. Read entry j of lists for case j. Use the same list for display 2j and display 2j+1. X and Y are explicit lists of pairs. X[i] has the supplier first and recipient second. Y[i] is X[i] in reverse order. The list need not be a chronological conversation. Each pair starts with a clean state and no answers carry across sessions. The session cost in this comparison is 384 preview positions plus two 384-position reads. Short uses two separate 192-position previews and two reads of 384. These three programs each process 1,152 visual positions per session.

## Equal exposure and minimum list size

Use each question k times in each role. A schedule corresponds to a four-by-four integer matrix with zero diagonal and all row and column sums k. Its reverse is its transpose. Require each unordered mixed pair to occur equally often, and the two within-source pairs equally often. The resulting same-source rate p may depend on the case. Each same-source pair has mass p/2 and each mixed pair (1−p)/4 within that case. Match the ordered pair counts of types, where a type contains the source and the long and short slot choices on both displays. Use the same schedule for every reader and quota cell. The twelve margins are X minus Short and Short minus Y in each cell.

Every such integer matrix is a sum of k permutations without fixed points. The positive support has a perfect matching because any r rows have total mass rk and each adjacent column contains at most k. Subtract an integer copy of that matching and repeat. Thus enumerating all sums covers every schedule, including repeated edges. There are nine distinct tables before exposure filters at k=1 and 42 at k=2.

For a fixed case compute a twelve-dimensional vector of margins for each admissible table. Averaging the selected vectors over cases gives the twelve global margins. Their minimum is no larger than any convex combination. The maximum of a given combination over the allowed tables separates by case. This verifies an upper bound with a list of nonnegative integer weights divided by their sum. The first relaxation at k=1 is too loose to settle the sign.

The [branch record](data/order-branches.json) partitions the possibilities for k=1. Tables are in lexicographic row order. Collapse only identical twelve-dimensional vectors, preserving first occurrence. At each split fix one case to each of its distinct possibilities in turn. At each leaf bound the minimum by a weighted sum as above, using the fixed choices on the path and maximizing over every other case. The verifier checks every child is present. The maximum of all leaf bounds is strictly negative. The search explores at most five fixed cases on any path. These are exact rational comparisons on the recorded numbers.

At k=2 the archived path has a strictly positive minimum. The recorded bound need not be tight. Eight sessions are therefore the smallest positive regular list size for this specification. This is a statement about these six measured response tables, this comparator, these exposure restrictions and the requirement to use each request equally often in both roles. It does not apply to arbitrary real grades assigned to tied or capped answers. At fixed schedules some such regradings remove a crossing.

## Why a universal crossing is impossible with uncertain grades

A separate review check uses four of the twelve margins. Let unstable mean a first-step top-logit tie or a true length cap. Free each unstable action grade independently in [0,1]. Combine all uses of the same physical call and reference average. For X minus Short, every supplied action identical to Short contributes zero on its recipient. All other supplied actions have a positive coefficient. Moving each free non-Short grade to zero and the free Short grade to one therefore minimizes this margin for every law. For Short minus Y reverse the assignments. Every individually minimized margin is a linear function of the directed probabilities, including the first answer.

Any pair of laws giving a strict crossing for every admissible regrade would have to make every individual minimum positive. The minimizing changes for different inequalities need not be compatible. Take the weighted mean of the following four minima.

| Margin | Weight |
|---|---:|
| 3B one, X minus Short | 16/50 |
| 7B one, X minus Short | 11/50 |
| 7B ratio, Short minus Y | 11/50 |
| SmolVLM2 ratio, Short minus Y | 12/50 |

These weights came from a post hoc diagnostic. Verify the resulting upper bound without fitting new schedules. Maximize this single linear combination within each case over the **continuous** typed orientations for the four rate knots. The structural reduction in [the order calculation](ORDER.md) still applies because two identical supplier types give the same action when compared to a fixed Short call. Reversal simply transposes the second pair of response matrices. Average the case maxima. The upper bound is negative even with separate p across cases. Thus no pair in this class guarantees all twelve strict inequalities for every allowed regrade. The result also covers the larger set that frees ties at any step. It does not imply every change of grades breaks the original example.

## Numerical sensitivity of the original short-document bounds

The same review program checks the separate [original-document guarantees](WORST_SUPPLIER.md). At a fixed law every signed difference is linear in the uncertain grades. A minimizing corner therefore exists. Enumerate each corner for each display and minimize the orientation score by integral circulation. Taking both minima in either order gives the exact sharp lower bound. It dominates the fast conservative J_L calculation from that study. Enumeration grows exponentially in the number of free physical actions. The observed tables have at most seven free actions in one cell of one display.

The original simultaneous resampling summaries keep their specified seeds. The follow-up repeats the full 60-coordinate family using 32 seed pairs, original groups at 261352 + 2i and linked groups at 261353 + 2i for i from 0 through 31. Record every limit, the range and median over batches, and the recalibration after pooling all 320,000 draws within each clustering. A change in sign here reflects numerical sensitivity to which bootstrap draws were sampled. The clustering comparison itself is not a test of the difference between two estimates.

## Optional search

For another candidate, install the [search dependencies](requirements-search.txt). Run `python -m analysis.order_short_search other-lists.json` or `python -m analysis.order_branches --find other-tree.json`. The search sees the observed twelve point margins. Flags do not enter its objective. The integer construction targets a feasible bound and can stop at 90% of the relaxed upper target. Different tied solutions may expose different unstable actions. The proofs above use the archived rational bounds and enumerated tables. They do not rely on a solver's declaration of optimality.
