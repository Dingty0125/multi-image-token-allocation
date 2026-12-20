# Which records determine a reuse decision?

Keep a fixed table of ANLS grades for every ordered display, question and favored slot. The question is always the one being answered. A policy chooses one favored slot per question for all six reader and allocation settings, before the identity of a possible recipient is known. This is a comparison of possible assignments with the observed data. It does not produce a selector that sees only pixels and text. See [common assignments](COMMON.md) and [the per-question data contract](ARRIVALS.md).

## Matching seven means

For each setting, call the own-question score C and the score with a uniformly chosen different question supplying the slot O. Write Z for the mean over uniform slots. When C exceeds Z, the borrowed increment is strictly greater than half the own increment exactly when J = 2O − C − Z is positive. We evaluate this condition without dividing by an estimated gain.

The seven numbers are the six original C values and the accuracy of the page choice against the original reference labels. Impose equality **in expectation** on all seven by adding each constraint and its negative. Minimize the maximum of J over the six settings. A negative optimum provides one common randomized counterexample to a majority in all six. A positive optimum only requires **some** setting to have positive J. It need not be the same setting for all assignments. We also minimize O − Z for each setting under the weaker restriction that all seven scores meet or exceed the measured values. These six minima may use different assignments.

The lower bounds follow by a weighted combination of diagnostics and constraints, as in the [joint certificate](COMMON.md). A feasible assignment attains each of these fourteen bounds. Three older intervals on individual objectives had nonzero widths below 10⁻¹⁸ on the original 0–1 scale. The command for transfer closure verifies that an existing assignment from the [page-only bounds](PAGE_FLOORS.md) satisfies all required floors and attains the corresponding lower endpoint in each case. It does not edit those intervals.

## Keeping the number of votes per page

Consider one display of n distinct questions and m pages. Let aᵢ be the favored page, gᵢₜ the grade if the reader favors t for question i, hₜ the number of questions choosing t and μₜ the mean of gᵢₜ over i. Write C, O and Z locally in this paragraph. Question i has hₜ − 1[aᵢ=t] possible suppliers of t among its n−1 partners. Thus

    (n−1)O = ∑ₜ hₜ μₜ − C.

No pairwise similarity measure is needed. In particular, at fixed h, increasing C decreases O and J. The effect on J of raising C by one unit is −(n+1)/(n−1) units. The identity holds display by display. In general a single pooled histogram or one global C cannot be used in this expression. A fixed pairing of questions need not obey it. For that problem use the [separate matching analysis](CHOICE_COUNTS.md).

The maximum C at each histogram can be calculated by processing questions in order. At an integer vector h of total i, keep the largest sum of grades among assignments of the first i questions. The value is the largest of the sums at h−eₜ increased by gᵢₜ over positive hₜ. Start at the zero vector with value zero. Replace largest by smallest for the opposite endpoint. The last action of every assignment gives one branch and each branch appends a feasible action. Induction therefore gives the extrema and an attaining assignment. This procedure is small for two or three pages. The count of states at layer i is the binomial coefficient (i+m−1 choose m−1).

The same extrema hold if only the expected counts equal the given integer h. For any matrix of probabilities with those column sums and unit row sums, delete edges of weight zero or one in the bipartite graph of questions and slots. Each remaining incident vertex has degree at least two since its residual weight is integral. Any nonempty remaining graph contains an even cycle. Alternately add and subtract a common small amount along the cycle. Pick the weakly improving direction for the objective and continue until at least one edge reaches zero or one. Repeating gives an integral assignment with no loss under the same margins. This proof uses no global score floors, and does not relax the discrete move budget below.

One move changes a vote from one slot to another in the same display. At fixed display size the least number of such moves between two histograms is half their L1 distance. Match the surpluses with the deficits one at a time to attain it. Swaps that leave counts unchanged are free. For each display, objective and exact move count, keep the smallest attainable weighted objective. Minimize the sum over displays at each total cost by splitting that total between the displays. Any cost split can be realized independently. Each whole assignment has one such split. The first nonpositive point gives the smallest move count permitting a failure. A later point need not be smaller.

We report both J and the version replacing C by its original value. The move analysis considers deterministic assignments without other constraints. A small threshold permits a failure under this relaxation only. There is no claim that such an assignment preserves all seven scores, or predicts the response of a new model.

## Replay

Run these from the package root with assertions enabled. The default uses archived certificates. The additional search dependencies are needed only with the optional `--search` switch for `analysis.seven`.

```sh
python -m analysis.seven double
python -m analysis.seven triple
python -m analysis.transfer_closure
python -m analysis.route_counts double
python -m analysis.route_counts triple
python -m unittest discover -s tests -p test_margins.py
```

The first two outputs include exact rational endpoints and the scores reached by every assignment. The default witnesses are stored in `data/transfer/seven-*.json.gz`. Indices are zero based. An extra probability is moved away from that row’s anchor. The route-count outputs include the full minimum curve for **exact** costs, and a first-crossing witness when one exists. Its rows follow the eligible display order. All computation uses the same component weights as the original answer experiment. None of these ranges quantifies sampling uncertainty.
