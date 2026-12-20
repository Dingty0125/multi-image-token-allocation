# When a partially visible image acquires weight

These are exact calculations for a two-layer example. The trained readers in the photo experiments use the uniform rule throughout. The example shows why a replication should specify that rule even after it specifies counts, total coefficients and weighted query positions.

Run the commands from this directory with Python 3.10 or later. They use the standard library.

```sh
python -BS partial_schedule.py --rho 0
python -BS partial_schedule.py --rho 0.03
python -BS partial_schedule.py --rho 0.04 --protect 1
python -BS -m analysis.partial_schedule
python -BS -m unittest discover -s tests -p test_partial_schedule.py
```

## One reader and one decision

The first image is the prediction. Take 288 sites in all and keep the original site order. The first image has k sites and coefficient sum s, each either 144 or 252. In order B, M, C, O the settings are (144,144), (144,252), (252,144), (252,252). The second image receives the remainder of both quantities. Inside an image all inputs have the same features. Use the opener construction in [the original calculation](analysis/onset_order.py). Read each formula at one site of the first image with the current key included in attention.

* The first layer averages a unit marker on the first opener, with equal base logits. With visible visual sum r(j) the value is 1/(1+r(j)). Retain this value only on first-image sites.
* At the question the second layer reads these values. Uniform suffix division, total 288 and five other unit keys give a scaled readout F = (s/k) times their sum. The factor 293 cancels the denominator. The other scaled coordinate is s. Pass if F exceeds 33/8 + s/288. All decisions compare exact rational values.
* At Q every r(j) equals j. The four decisions in B, M, C, O order are 0101 for every calculation here. At P ordinary uniform division uses a = s/k and r(j) = aj. The four decisions are then 0011. Thus B misses, O succeeds, and each start has a different successful control.

## Changing the partial rows

At P keep both anchors, all positions and features, the second image, all full rows, delimiters and suffix fixed. Consider first-image queries with j of k keys visible, 1 through k−1. Before the causal mask, a permissible row has k multipliers summing to s, each within a relative distance rho of a. Hidden keys have no effect. Equivalently the visible coefficients must admit such a completion. Constrain rho to [0,1).

Visible deviations from a cancel hidden deviations. The sharp bound on the absolute change in r(j) is a times rho times min(j,k−j). The calculator uses the positive endpoint in C and the negative endpoint in M at every partial row. It is possible to divide the visible sum equally over the j visible keys, and the residual equally over the remaining k−j keys. The analysis also checks a single vector shared by all partial rows. Scale the first half up and last half down for C, reverse for M and leave a middle odd key alone. The two constructions have the same visible sums here. They need not yield the same attention with unequal logits or values. Neither looks at future content.

The extremal path simultaneously maximizes M and minimizes C. The option `--protect 1` fixes the entire first row as well. In that case use the extreme rule only from j = 2 to k−1.

| First row | C first fails within | M starts passing above a root within |
| --- | --- | --- |
| Free | (0.026976, 0.026977) | (0.030238, 0.030239) |
| Fixed | (0.028049, 0.028050) | (0.033520, 0.033521) |

The brackets have strict opposite signs at their endpoints. C fails at its root. M fails at its own root and passes above it. The M root is the infimum radius allowing a strict reversal in this design. Strict reversal requires exceeding it. The unperturbed schedule stays feasible throughout. Along this extremal path, 3% gives 0001, and 4% gives 0101 even with the first row fixed. The original comparison 001 against 100 also changes, from a tie to a win for 001. The bit labels alone do not encode the partial rows.

[The analysis](analysis/partial_schedule.py) checks the two realizations, the decisions, the brackets and inequalities for a separate family of midpoint thresholds. Designs across sizes may use different readout weights. The margins are on the scaled F axis. These calculations measure no frequency or sensitivity in a trained reader. For empirical comparisons see [paired starts](PHOTO_MATCH.md), [the factorial design](FACTOR.md) and [the linked outcomes](AGREEMENT.md).
