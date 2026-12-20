# Changes by question and by threshold

A gain is an increase in grade from the balanced reader to the joint allocation. A partial gain from 0 to 0.5 and a partial gain from 0.5 to 1 on the same input do not cross any common threshold. The original split [by threshold](GAIN_TURNOVER.md) and a split by question can therefore measure different things.

From this directory run

```sh
python -m analysis.credit_turnover
python -m unittest discover -s tests -p test_credit_turnover.py
```

This uses the same four grades as [the paired comparisons](PORTABLE.md) in each of 834 two-page MP-DocVQA records. It compares 192 with 768 total retained positions. Grades are averaged within a connected component and then across the 173 components. Each run uses the recorded preview direction. Page annotations never determine that direction. D uses ANLS and L uses literal matches.

For each request, measure how the signed contribution to H changes from low to high width. Group requests by whether they improve only at low width, only at high width, at both widths over disjoint intervals, at both with a positive overlap, or at neither. Count all five classes before weighting. Compute S on the overlapping parts and E outside them. The entries named after these classes give contributions to E. The once entry adds the first two contributions. The twice entry adds S to the next two. Neither contributes zero. Both partitions sum to the same signed change, before rounding.

The output uses fractions. Multiply estimates by 100 to get points. The subdivision is descriptive. The original simultaneous intervals on S and E belong to [the full width analysis](RATES.md). They do not apply to the two new terms. The tests include the two-request example from the paper and exhaust all eight-tuples on the three-grade grid.
