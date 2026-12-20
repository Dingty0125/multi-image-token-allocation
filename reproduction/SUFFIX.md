# What one optimal coverage curve leaves undecided

Take a 24 by 16 grid of unit-spaced visual positions. The [coverage traversal](GRID_TIES.md) G starts nearest the center and adds a point farthest from the current set, breaking ties by increasing row-major index. Write d(x) for the distance from x to its nearest selected point. This experiment fixes G's initial choices through its first prefix with maximum d(x) equal to one.

## Finite calculation

Every remaining point then has distance at least one by separation and at most one by coverage. Adding any of them leaves all other omitted points at distance one. All suffixes are legal choices among maximizers. At every later size k the sorted vector consists of k zeros and N−k ones. It is coordinatewise minimal among all k-site masks. Earlier steps also agree because all extensions share the same history. The histogram cannot determine which cells have zero distance.

The prefix length t is 123 for receipts and 247 for a 32 by 24 document grid. These are the first such points on this particular traversal. Tiling with four suitably placed points per 4 by 4 block achieves radius one on receipts with 96 sites. The first three sites of G are noncollinear. Fixing their matched distances to a new point fixes its coordinates by subtracting the squared-distance equations. The [reflection control](GRID_TIES.md) keeps those distances but changes the early choices. Here we hold the early choices and nearest-distance histograms fixed. Retained locations return to causal order before the model sees them. The shared history describes selection and implies no reusable decoder prefix.

At size k there are exactly C(N−t,k−t) masks, where C denotes a binomial coefficient. For fixed additive site weights, the smallest and largest retained sums use the smallest or largest k−t remaining entries. The corresponding sorted orders attain these extrema for all k at once. A uniform completion includes each remaining site with probability (k−t)/(N−t). These statements pertain to additive quantities. Accuracy need not be additive or monotone.

```sh
python -m analysis.plateau
python -m analysis.area
python -m unittest discover -s tests -p test_suffix.py
python -m unittest discover -s tests -p test_area_exchange.py
```

The first two commands use only the standard library. They reproduce the exact grid calculations, count checks on five smaller grids and area summaries. The extra tests need NumPy for the model-output and permutation examples.

## Frozen completions

Keep the initial 123 sites. Use linear order on the residual for G. A orders the same residual by decreasing single-image feature saliency with a lower-index tie break. J orders it by the SHA-256 digest of the ASCII string `261270|j`, replacing j by the decimal site number without leading zeros. J is one fixed spatial reference. Before pruning, the reader still encodes both receipt images jointly. Neither the prompt nor a box enters the rankings.

The original [mixed controls](MIXED.md) supply both low masks and low scores for the shared 96-position endpoint. All counts there are at most 84. At 384 positions, one ordinary call has 14 rows per request. Nine assign the three orders to two images with 192 positions each. Four rows give 336 positions to either side under G or A. One SS reference uses full saliency order from its first choice. For GG and AA, separate calls with stored prefixes generate seven responses per order using three physical allocations and the [four readings](PROTOCOL.md). The smaller side under 7 to 1 uses the first 48 positions common to G and A. The two readers generate 41,664 responses each over the same 186 groups of eight requests. These counts exclude development checks. Index the outputs only after generation, using the original 3B preview. AG uses A on the predicted image. GA uses it on the opposite image.

## Response checks

The [setup](RERUN.md) describes the execution switch. Run both development blocks and inspect both reports before full inference. Check eight uncompressed stock generations, first logits and embeddings, reversals and all 48 native comparisons for each of the three-row and 14-row references per reader. Disagreement counts identify the correct side under each grade. Check all 56 split and 32 ordinary overlaps against earlier outputs. Retain any failures for investigation. The commands without `--run` print plans.

```sh
python -m rerun.jobs sfsm3 sfsm7
python -m rerun.suffix sfsm3 sfsm7 --work work
python -m rerun.jobs sftrain3 sftrain7
python -m rerun.suffix sftrain3 sftrain7 --work work
python -m analysis.suffix --data work/graded
```

Regrade the mixed and all upstream parents before using fresh grades. The bundled analysis uses `python -m analysis.suffix` when the two suffix archives are present. The ordinary family has 28 comparisons across both readers. AA must beat both GG and JJ to support an advantage over both common spatial references. A benefit of directional AG requires superiority to GG, AA and GA together. The corresponding AJ comparison uses JJ, AA and JA. A difference from SS or from either skewed allocation requires its own comparison.

The source family has 16 comparisons. Write D for M minus C with nominal total 384. D0 is the shared low GG score difference. The high difference DA minus DG equals the difference of changes from D0. It also equals the change in M minus the change in C. A switch in which intervention wins requires opposite supported signs at the high endpoint plus a supported direct difference. Divide raw numerators by 1,488. An adverse sample bound allows each capped or tied answer any grade in [0,1], cancelling the shared low term first.

Both families use the maximum absolute standardized deviation over 10,000 intact-pair bootstrap samples, with seeds 261271 and 261273, separately for parsed amount and literal matching. The next seed in each family gives 99,999 sign flips plus the observed assignment, with Holm correction as a sensitivity under symmetry. Only nonconstant signed simultaneous intervals excluding zero support directional claims. No family corrects for the full adaptive research process.

## Descriptive amount-area checks

The [box conventions](GRID_TIES.md) define one normalized area vector per receipt. For one common completion, sort the site-wise means to get the sharp interval across all orders. The uniform mean and standard deviation use sampling without replacement from the residual entries of that vector. If z of the M remaining sites have zero area across every image, the fraction of completions adding zero area when m are selected is C(z,m)/C(M,m). A deterministic traversal has no sampling probability under its own tie rule. The uniform reference describes how many other choices are possible.

To separate spatial concentration from matching the specific image, apply each existing mask to every other receipt in unchanged grid coordinates. For n images, site j has a sum of normalized areas a, an inclusion count f and a sum b of areas on images selecting j. The own-mask mean sums b/n across sites. The mean over all ordered nonself assignments sums (af−b)/(n(n−1)). It also equals the expected mean under uniform derangements of the mask collection. The mean over donors minus G and the own-minus-donor gap sum to the total advantage over G. The restricted version uses only donors with exactly equal canvas content bounds and drops singleton groups. Every eligible target retains equal weight. This check uses additional pooled sums of own overlap and within-group donor averages. It is conditional on the observed layout patterns. Format and text density may still matter.

The small `data/area.json.gz` archive holds these aggregate statistics. No mask row, question, annotation or image identifier is needed to run the analysis. To recompute the aggregates from scratch, verify the training Parquet files, index and both receipt runs first. In the root of the code package run the following CPU programs, which require the original training data and the reading orders saved under `work`.

```sh
export ARIS_WORK="$PWD/rerun"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
(cd work && python -B "$ARIS_WORK/programs/suffix_overlap.py")
(cd work && python -B "$ARIS_WORK/programs/area_exchange.py")
(cd work && python -B "$ARIS_WORK/programs/area_pool.py")
```

The last program also prints hashes of the two reader inputs. The aggregate archive omits these machine-run digests. The direct receipt-level program uses all ordered pairs, whereas the pooled check recovers the same overall mean from site sums. Only the geometry calculations use the boxes, after the four site orders have been fixed. An amount rectangle can intersect a cell without the reader extracting its text. A retained feature can also encode surrounding content.
