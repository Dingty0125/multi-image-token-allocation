# A single choice for several readers

Given the menus in [the transfer analysis](TRANSFER.md), can one page assignment retain the original answer scores yet lose most of the benefit when another question supplies the page? The setting fixes every recorded grade conditional on the input and which page the reader favors. Every setting must receive the **same page choice**. A different distribution can be used for another ordered gallery or question. In each case the supplier and the answer recipient are distinct when computing the borrowed score. Choices may depend on all these recorded grades. They cannot adapt to the recipient, actual partition, or reader. A witness need not be predictable from pixels and text.

## Constraints and outcomes

The six settings are Qwen2.5-VL-3B, Qwen2.5-VL-7B and SmolVLM2 with either a 336/48 split or all 384 slots on one page for two-page inputs. See the [three-page conventions](ARRIVALS.md) for allocation of the remainder. We use only primary ANLS in the joint analysis. The common localization response is the fraction of references naming the chosen slot. Means weight components equally before conditioning on a second request. As in the original analysis, singleton galleries enter each component denominator before conditioning. Both displays of each constructed pair have the same weight.

A floor requires a score at least as large as the recorded own score. The **Answers** condition imposes all six answer floors. **Answers+Page** adds the corresponding page localization floor. For a single target setting **Individual+Page** imposes only its own floor and the page floor. The individual setting alone is covered in the [separate calculations](TRANSFER.md).

Write C for the expected own score of a proposed assignment, O for the average when borrowing from a uniformly chosen different question in the same gallery and Z for the uniform-page reference. The recorded assignment has own score C*. Test J = 2O − C − Z individually in each setting and the maximum over all six settings for the two common conditions. The minimax version asks if one assignment can violate the majority criterion in every setting. It takes the maximum **after** averaging each score over all choices. Also use the stricter diagnostic Jfix = 2O − C* − Z for that minimax question. Under the common conditions Jfix ≥ J in every cell. If C* > Z and Jfix < 0 then the borrowed score fails to retain even half of the recorded gain. A negative J alone permits the borrowed score to exceed Z.

In the controlled four-question panel, also test H − M, the [partner contrast](FOUR_REQUESTS.md). It has no built-in zero threshold for majority retention. The page annotations illustrate the distinction. Let g be the indicator that the supplier chooses its own source. Its same-source partner gets credit g, and both opposite-source partners get 1−g. For that supplier, after dividing out its weight,

    C contribution = g
    O contribution = (2−g)/3
    Z contribution = 1/2
    H − M contribution = (g−(1−g))/2 = g−1/2
    J contribution = 2(2−g)/3 − g − 1/2 = −5(g−1/2)/3.

For this calibration an above-chance source choice mechanically implies a positive partner contrast and a negative transfer margin. Reader scores need separate measurements.

## Verification by two inequalities

For each displayed input i and action t form a vector b(i,t) of weighted score changes relative to its recorded action and a vector d(i,t) of weighted diagnostic contributions. Write x(i,t) for the probability of action t at input i. These probabilities are nonnegative and sum to one for each input. Let B and D be the sums of the respective vectors weighted by x. Feasibility means B ≥ 0 coordinate by coordinate. With a single target D has just one entry. For any probability vector a over diagnostics and nonnegative price vector y over floors,

    max D ≥ a·D ≥ a·D − y·B
          = sum_i sum_t x(i,t) [a·d(i,t) − y·b(i,t)]
          ≥ sum_i min_t [a·d(i,t) − y·b(i,t)].

This gives a lower bound even when the optimization is incomplete. The largest diagnostic attained by a feasible assignment is an upper bound on the minimum. Coincident rational values certify the optimum. A strictly positive lower bound forces at least one positive diagnostic, possibly a different one for different assignments. A nonpositive upper bound exhibits an exception to strict positivity. A strictly negative upper bound exhibits simultaneous negativity. Certificates compare fractions before any display rounding. All statements are conditional on the input and response tables.

The optional search minimizes a free scalar η with one inequality D(j) ≤ η per diagnostic. Suppose there are n inputs, k floors and m diagnostics. The recorded assignment is feasible. The assignment domain is compact and the objective continuous, so the minimum exists. At the optimum the face with η fixed to this minimum is bounded and contains a vertex, which is also a vertex of the feasible polyhedron. At a vertex with r positive choices, the r choice variables and η must have r+1 independent active equations after the other variables are fixed to zero. Otherwise one could perturb both ways by a sufficiently small amount, preserving all active constraints and respecting strictly slack inequalities. There are only n normalization equations and at most k+m other active inequalities. Thus r−n ≤ k+m−1.

A basic solution here has at most twelve extra choices. If the support sizes are r(i), the number of deterministic assignments on this support is their product, at most 2 raised to the sum of r(i)−1 since each r(i) ≤ 2^(r(i)−1). The checker enumerates all those assignments, including any with three choices at an input. This checks at most 4,096 roundings per certificate. Failure within a support leaves other deterministic assignments open. For example, a single choice between diagnostic vectors (1,−1) and (−1,1) can give a maximum of zero only by mixing with equal probabilities. Each pure choice gives one.

## Running the checks

From this directory run a panel only once all three reader files and its [underlying input records](ARRIVALS.md) are present. The panels are independent of one another.

```sh
python -m analysis.transfer_joint double
python -m analysis.transfer_joint triple
python -m analysis.transfer_joint window
python -m analysis.transfer_joint double --record J/Answers+Page/Max
python -m unittest discover -s tests -p test_transfer_lp.py
```

Install [NumPy](requirements-analysis.txt) for the shared input readers. Each command verifies the corresponding primary selector, archived reader tables and the records in `data/transfer/joint-*.json.gz`. A joint certificate alone cannot reconstruct the grades. SciPy is optional for these checks. An anchor array gives one slot per input in gallery order, excluding singleton galleries. Each extra item is an input index, a different slot and its probability, all indices starting at zero. Remaining probability stays on the anchor. Prices and diagnostic weights follow the displayed floor and goal order. See the [problem construction](analysis/transfer_joint.py) and the [certificate checker](analysis/transfer_lp.py).

To search for assignments, install the optional [search dependencies](requirements-search.txt) and add `--search`. Numerical linear programming proposes active constraints. The code solves a small set of independent equations with rational arithmetic and checks the resulting probabilities, all inequalities and every dual action cost. If this fails it retains a feasible assignment and a valid lower bound, reporting any remaining gap. Different valid optimal assignments can produce different rounding sets.
