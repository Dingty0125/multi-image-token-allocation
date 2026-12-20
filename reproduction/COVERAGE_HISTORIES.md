# Counting masks that reproduce an entire coverage history

This exact computation uses the standard library only. From the repository root run the following.

```sh
python -m analysis.coverage_histories
python -m analysis.coverage_histories --grid 24 16 --json
python -m unittest discover -s tests -p test_coverage_histories.py
```

The two default grids have 384 and 768 sites. Each starts nearest the center and then selects the site farthest from its nearest retained point. Break ties by the smallest row-major index in this **reference** order. During the count, keep the first site and the unordered membership of each block of equal insertion distance. Allow different choices within those blocks. Each reported mask is a set of sites at a specific width and occurs in at least one complete order satisfying all the conditions. Results are exact within this family. They give lower bounds on ambiguity if no block memberships are specified.

## Two different observations

1. The `maximum` column requires the complete sequence of covering radii. All permutations inside an equal-distance block are legal. Each member of a block with insertion distance r begins at distance r to the preceding set. Any two members are at least r apart, by considering the later one. Consequently the radius stays at r while any block members remain. The mask count is an ordinary binomial coefficient.
2. The `histogram` column additionally preserves the entire sorted list of distances from the grid to the selected set after **every** step. The identities of grid sites with a given distance are hidden. Keeping them instead would reveal the selected set from the zeros. A matched histogram need not preserve matched pairwise distances between survivors. [The reflection experiment](GRID_TIES.md) studies that stronger geometric requirement under a different initial choice.

For a partial block S and distance threshold a below r, consider sites that were still uncovered at a when the block started. Each has a set of block members that can cover it at a. The new number covered is the number of these sets that intersect S, with multiplicity. All distinct thresholds suffice. Threshold zero contributes the current size. At the last [unit-distance block](SUFFIX.md) there is no further test.

## Computation

The program finds pairs whose transposition preserves the incidence counts for every threshold. Within each resulting equivalence class, a subset can be replaced by any subset of the same size. The search uses one representative per vector of such counts. It adds one site at a time, checks the histograms and then works backward to remove states that could reproduce the initial steps but could never complete a valid traversal. Each surviving vector contributes the product of within-class binomial coefficients. For complete order counts, each edge contributes as many choices as there are remaining sites in the incremented class. Large instances with few symmetries can require exponential time and memory.

## Constructing an alternative

For a particular width, maximize the number of replacements from the reference among orders preserving every histogram. A score of one on the originally omitted sites implements this objective. The alternative below still agrees at the end of every block. The optimum at a second width may require another order.

```python
from analysis.coverage_histories import grid, solve, traversal

d, start = grid(24, 16)
p, blocks = solve(d, start)
k = 84
b = next(z for z in blocks if z.start < k <= z.start + len(z.points))
weight = [int(i not in p[:k]) for i in range(len(p))]
order = b.choose(k - b.start, weight)
q = p[:b.start] + order + p[b.start + len(order):]
assert [s[1:] for s in traversal(d, start, p)] == [s[1:] for s in traversal(d, start, q)]
print(b.count(k - b.start), len(set(q[:k]) - set(p[:k])))
```

The output is 78,931,952 masks and eight possible replacements relative to this reference. An arbitrary additive utility can be used in place of this weight. Within each class take the required number of highest-weight sites and maximize the sum over all viable vectors at the desired size. Every such subset has a complete witness since sites of a class can be relabeled throughout the entire path. Counting or optimizing geometric alternatives alone says nothing about scores of a model on them.
