# Alternative assignments and extra positions on one image

Each experiment in this guide reuses measured outputs from the [rate study](RATES.md) and [additional receipts](RECEIPTS.md). All comparisons retain errors by the 3B preview. The original photo and receipt panels use 136 and 36 pairs. The additional CORD training partition provides 186 more pairs. MP-DocVQA contributes 173 connected document groups. Each group receives equal weight within its own panel. We do not pool accuracy on photos or receipts with ANLS on documents.

Use Python with NumPy as in the [main guide](README.md). The commands below run on bundled data and need no model or network access. Each procedure reconstructs the decisions from the independent preview records before reading the grades. Append `--full` for JSON details and `--exact` for the literal scoring sensitivity. All input grades and full-precision results are fractions. The default display scales differences by 100.

## What does the forecast contribute?

```sh
python -m analysis.assignment
python -m analysis.assignment --full
python -m analysis.assignment --exact --full
```

B, M, C and O stand for balanced, coefficient change, count change and both. The order of the two images and the question stay fixed throughout. For any action A, take the mean of the grades with the two different assignments. This gives the expected grade A(*) of a fair coin choosing a source. The reader can still use the question. Only the allocation rule ignores what the preview says. Write V(A) for the difference between acting on the preview A(p) and that mean. A(*) is calculated by averaging both grades. No extra randomness enters the estimate.

```text
D(p) = M(p) - C(p)
D(*) = M(*) - C(*)
D(p) = D(*) + V(M) - V(C)
```

The same identity holds for a change in D between two widths. If an input-independent mixture follows the preview with probability w and otherwise uses a fair coin, its expected contrast equals D(*) + w times the difference in V. This formula covers randomization between the recorded interventions. It does not interpolate logit values. Positive lower bounds on both endpoint changes, with the preview and with a fair coin, imply positive changes for every common w in the unit interval. A **reversal** additionally requires the measured low and high differences to have supported opposite signs in both rules. A direction with an interval covering zero is unresolved.

The 280 simultaneous intervals cover seven quantities at two low endpoints, their common high endpoint and both changes in all eight panels. The low endpoints are called `f1` and `n1`. They use the same count K but different coefficient sums, N and K. The high endpoint `n4` has K = N. The four-width curves with counts of adjacent increases are descriptive. They cannot establish a law for intermediate widths.

## Can either control win against the best of the other's choices?

```sh
python -m analysis.finite_controls
python -m analysis.finite_controls --full
python -m analysis.finite_controls --exact --full
```

For each request let U(M) be the highest grade among B and both directions of M. Define U(C) analogously. These choices have access to the **answer**, including the ability to discard both directions and go back to B. By contrast, M, C and O with no U use the prediction made before grading. All readings use the same width, the same coefficient total and the same reader. The targeted actions use a ratio of 7 to 1. The output also reports the two maxima without B. An abstention can matter even if reversing direction does not.

If C beats U(M) on average, every rule choosing just one of those three stored readings per request has a lower observed mean than C. This follows because averaging any convex combination of a request's three grades cannot beat the largest one. The same argument applies to M versus U(C) and to O against either upper bound. A failure to win against the bound does not supply an executable selector. Further choices of spatial ordering, a new model, a changed prompt, repeated inference and aggregation, or a continuous weight rule are outside this finite comparison.

In each family all listed comparisons are estimated jointly. The 120 contrasts in the first analysis cover both readers, four panels, three endpoints and five differences. The analysis was proposed after seeing the main results. The three-choice comparison reuses the original batch layout. The extension below, when available, compares three choices with nine on a new batch layout and uses only the 75 responses recorded in that layout. The nine choices include B as well as both directions at 5 to 3, 3 to 1, 7 to 1 and 15 to 1. Use the command for a model only when its file is present in `data/strength`.

```sh
python -m analysis.finite_controls --extended 3 --full
python -m analysis.finite_controls --extended 3 --exact --full
```

Each extended family has 30 contrasts per reader and score. A test of both directions requires a positive lower bound for C minus U(M) at fixed low and for M minus U(C) at high against the same size of menu. All ratios in the larger menu are available to the answer-informed comparison, while the proposed single action keeps its original ratio. The `flag_min` and `flag_max` fields let each flagged output score range over the unit interval. If B occurs on both sides, the bound uses the same B value twice. Capping without a stop and first-step ties are flagged in the first analysis. The extension includes all recorded ties through stopping.

## Keep every retained index of one image fixed

```sh
python -m analysis.fixed_other
python -m analysis.fixed_other --full
python -m analysis.fixed_other --exact --full
```

The low balanced mask has 48 sites in each image. The high mask gives the selected image 336 sites and leaves the other at exactly its original 48. Double these counts on native pages. The coefficient sum remains N. The low B to high C gain uses equal source sums. The low M to high O gain uses the same two physical masks but assigns seven eighths of the sum to the selected image. Subtracting the first gain from the second gives the interaction. Two further contrasts use the opposite direction of high C. The 40 simultaneous intervals cover all eight panels. These count changes can alter the contextual states even at untouched sites. Growing the source also reduces its coefficient per key.

All three analyses use 10,000 whole-group bootstrap draws with a common maximum absolute standardized deviation within the named family. Reader sizes use the same sampled group indices within a panel. Scores and literal results use separate families. These analyses describe the examined comparisons after exploratory work. The intervals do not account for the search over research questions. The flag bounds concern the finite observed records and do not imply immunity to a different backend.

After [recreating predictions](RERUN.md), this extra command checks each pair of physical lists in both directions, the unchanged prompt, question count, coefficient assignments and exact preserved indices.

```sh
python -m rerun.fixed_other kheval3 kheval7 kceval3 kceval7 kdeval3 kdeval7 rktrain3 rktrain7
```
