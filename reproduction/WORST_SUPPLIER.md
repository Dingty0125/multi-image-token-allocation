# What can a different supplier guarantee on the recorded questions?

This is a retrospective analysis of the two [original short-document panels](ARRIVALS.md). The [order analysis](ORDER.md) had already revealed the nominal lower endpoints before this question was specified. This follow-up checks which conclusions persist when changing role constraints, conditioning on observed variation in the chosen slot, allowing arbitrary credit on unstable generations and resampling components. It adds no GPU run. The bounds apply to second answers on these fixed galleries, with no previous decoded history. They do not give speed or general-purpose accuracy guarantees.

## Recompute

Run with the [analysis environment](requirements-analysis.txt).

```sh
python -m analysis.order_floor --out floor.json --certificates floor-cases.json.gz
python -m unittest discover -s tests -p 'test_order_floor.py'
```

To verify the [cross-panel component links](data/order-groups.json) using the original local MP index, run `python -m rerun.order_groups WORK data/order-groups.json` with the directory containing mp_data in place of WORK. The file stores group membership, fingerprints of the recording order and counts. It contains no question text.

## Three nested minima

Each display has n distinct requests and m slots. Use one grade per recipient and chosen page, averaging any duplicate reference records first. Let C be the mean own-choice grade and Z the mean grade with a uniform slot choice. Let O be the second grade averaged over all ordered pairs of different questions. All three minima below retain a uniform second recipient and a different first question. Within each display, hold the grades and choices fixed.

* **L** minimizes the second grade with the probability of every unordered pair fixed at 2/[n(n−1)] and both role frequencies uniform. Changing the direction of a request pair is allowed when it preserves both marginals.
* **D** minimizes over all joint laws with uniform role frequencies. A minimizing assignment is a permutation with no fixed points.
* **I** allows every recipient to use its own worst supplier from the other questions. Column minima suffice. Supplier frequencies can now change. C is still a control on the same recipients. It need no longer equal the first grade of a session under this last law.

The nested classes imply I ≤ D ≤ L ≤ O. If C exceeds Z, retention of more than half the own-choice advantage at a given minimum U is equivalent to 2U−C−Z > 0. The five measured margins per cell are T = C−Z, J_L = 2L−C−Z, J_D = 2D−C−Z, D−Z and I−Z. Aggregate case means with the original eligible masses before forming any ratio. Compute the same quantities within displays where the long preview makes different choices across questions. On the other displays every supplier gives the same slot, so I = D = L = O = C. This split is a diagnostic using all observed long choices, with no oracle source labels. It is not a free way to identify a safe display before seeing more questions.

## Lower bounds with uncertain grades

For each display, recipient and page use one scalar grade shared across all appearances of that physical call. Free a flagged grade over [0,1] and keep other grades fixed. Do this separately for a true length cap or a tie at the first token, and for a true cap or any-step tie. A normal stop at the last allowed step does not count as a cap. Different free scalars may vary independently. Earlier point comparisons and fixed-witness sensitivities keep their original schedules.

Consider J_D. For fixed grades the minimum over uniform roles is attained by a derangement. For recipient j assigned to supplier i, the signed cost uses twice the grade of the supplied choice minus the own grade and the uniform mean for that recipient. Combine coefficients of identical pages before optimizing a free grade. For coefficient w the minimum contribution is min(0,w). Since a derangement assigns exactly one supplier to each recipient, choices of uncertain scalars separate between recipients. Thus minimizing this signed cost per edge and then finding a least-cost derangement gives the exact minimum over every workload and every allowed grade change. Use the same argument for D−Z with a single supplied grade and no own subtraction. For I−Z replace assignment by independent minima. T requires only the own and uniform coefficients. The price records are on the common integer scale named in each certificate.

For J_L compute a sufficient lower bound. In a conditional column the supplier probabilities are at most 2/(n−1) and sum to one. Drop the other columns’ consistency constraints. With the grades fixed, fill mass greedily up to the cap on the smallest signed costs, including a final fractional position if needed. Exchanging mass from a larger cost to a smaller unsaturated cost proves optimality. For fixed probabilities a minimizing grade vector is a vertex of the box of free grades. At most three physical actions give at most eight such vertices. Minimizing over this finite list and then applying the cap rule therefore gives the relaxed lower bound for that column. Average these bounds. Apply the same argument to the change in the signed margin relative to the recorded grades at the **same** supplier assignment, then add that minimum change to the nominal J_L. Each procedure gives a valid lower bound for every coupled law. Take their maximum and the exact J_D lower endpoint within each display, then average. A nonpositive result for this sufficient bound leaves the sign unresolved. Every individual signed minimum can use its own adverse grades.

## Component sensitivity

Take 10,000 draws with replacement, sampling intact document components. Use seed 261350, drawing the two-page and three-page component tables in sequence. Keep 173 and 80 groups including ineligible zeros. Within each draw divide by the eligible mass for the corresponding panel and subset. The second sensitivity joins components with an equal raw question byte digest across either panel before resampling, including singleton displays. Draw 210 groups once per replicate with seed 261351 and apply the same multiplicities to both panels.

For each subset and clustering, calibrate one simultaneous 95% summary of all 60 margins using the linearly interpolated 95th percentile of the maximum absolute centered bootstrap deviation divided by the corresponding bootstrap standard deviation with ddof 1. A scale no greater than 1e−12 has no directional decision. A vanished denominator voids the corresponding family. The constant-choice subset has point summaries only. These exploratory intervals describe component variation under the given grouping. They do not adjust for the choice to study these endpoints after seeing the data. They do not resample questions within a display, training runs or live requests. They are separate from the deterministic changes in flagged grades.
