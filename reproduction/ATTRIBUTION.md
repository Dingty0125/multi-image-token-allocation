# What can an interaction change?

Use the existing [encoding panel](ENCODING.md). This is a retrospective accounting check on the observed questions. It does not add a new inferential family or use another evaluation sample. From the root of this package, use Python 3.11 or newer with assertions enabled.

```sh
python -m unittest discover -s tests -p test_attribution.py
python -m analysis.attribution
```

The command reads both encoding archives, including the 16 misrouted requests. All cells use the indicated side from the same frozen preview. There are 186 image pairs, two displays and four questions per display. For each reader and ranking, compare separate and joint encoding with two grades. Only 3B has a spatial control in this panel. For each, the 96-position setting has either 384 nominal units (`f1`) or 96 units (`n1`). Both alternatives use the same 384-position endpoint with 384 units. Nominal units are sums of per-key coefficients before attention is normalized.

## Interpretation

For each binary grade let B denote the balanced condition, M the change in coefficient sums alone, C the change in counts alone and O the change in both. A change favors the indicated side in the ratio seven to one. The difference D = M − C compares the improvements from B. It also compares the two losses from undoing one change at O. Both comparisons are exact even with interaction I = O − M − C + B.

If we instead explain the total O − B along a sequence of two changes, the second change absorbs the interaction. When coefficients change first, the difference between the two assigned increments is D − I. When counts change first it is D + I. A mixture that uses count first with probability q yields D + (2q − 1)I. Half and half returns the original D. Considering both extremes also tests the stronger ordering that every marginal improvement on one axis exceeds every marginal improvement on the other, after taking the mean for each margin.

## Output

Integers are sums across 1,488 requests. Divide by 1,488 for averages. The order can be shared globally, assigned separately per image pair or assigned separately for each displayed question. For a partition into blocks, the range has center equal to the sum of D and radius equal to the sum over blocks of the absolute block sum of I. Both endpoints are attained by choosing the order using the sign of the block sum. This retrospective stress test can use outcomes unknown to a deployed system. The ranges are neither bootstrap intervals nor performance guarantees.

Within each low-width setting, `low` and `high` give the endpoints. `change` applies the calculation to high minus low with the same order for each unit. `independent_change` gives the extreme differences of endpoints allowing different orders at the two widths. `strict_reversal` requires a strictly negative low difference and a strictly positive high difference for every allowed order. The output also supplies the underlying four counts for each width and nominal total. A strictly positive change alone need not imply a reversal.
