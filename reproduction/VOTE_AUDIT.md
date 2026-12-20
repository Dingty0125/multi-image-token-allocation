# Robustness to reassigning recorded decisions with missing grades

[Fixing the decisions](SELECTED.md) asks whether one assignment retains a majority of its own gain. [Fixing the counts](MARGINS.md) also allows other assignments giving each page the same number of votes. The latter calculation originally had every grade. Here both degrees of freedom are present at once.

## Run the check

Use the [same log format](SELECTED.md), including all the selected grades. The first two commands use the standard library. They compute the guarantee for all assignments consistent with those counts and all remaining free grades.

```sh
python -m analysis.vote_audit example/selected.json --next 1
python -m analysis.vote_audit example/selected.json --extra example/extra.json --next 1
python -m analysis.vote_cost double
python -m analysis.vote_cost triple
python -m unittest discover -s tests -p test_votes.py
```

Indices in the extra file still refer to the **originally recorded** input and favored slot. Changing a hypothetical assignment never changes the identities of revealed entries. The first two commands return exact lower bounds and a worst assignment under each diagnostic. To attain a lower bound leave known entries unchanged and give each missing grade one if its final coefficient is negative and zero otherwise.

A true value of `both_positive` guarantees C−Z and J are strictly positive under every permitted reassignment and every completion. Here C is the mean score for a question’s own decision, O uses another question chosen uniformly from the same ordered display, Z is a uniform favored slot and J = 2O − C − Z. A false value need not reflect an observed failure. An unknown answer could be what makes a bad outcome feasible.

## Calculation

Fix a display with n questions, m pages and counts h. Under a proposed assignment let b be one if a question chooses page t and zero otherwise. The coefficients of its grade at t, before row weighting, are

    C−Z     b − 1/m
    J       2(hₜ − b)/(n−1) − b − 1/m.

For each row and hypothetical chosen page, minimize each unknown grade's contribution separately. Its least value is the smaller of zero and the coefficient. Use the measured contribution for observed entries. Add the contributions to get a row cost for that choice. For a fixed complete assignment all these minima can be attained simultaneously within one diagnostic because the missing entries are independent box variables.

Copy each page t into hₜ identical columns. The minimum cost of assigning each input to a different column is the sharp lower bound on the display total. Each assignment of columns obeys the counts. Every allowed assignment of pages lifts to such an assignment by matching the corresponding copies. The program uses the Hungarian algorithm with exact integer costs on a common denominator. It checks row and column prices whose sum on each edge is at most its cost. Any permutation then costs at least the sum of all prices. Equality on the reported permutation verifies the minimum. Apply row weights, sum over displays, and repeat for the second diagnostic.

This also permits randomized assignments whose **expected** column counts are the original integers on each display. The table must remain fixed across random choices. For any fixed completion, the integral assignment argument in the [count guide](MARGINS.md) gives an equally low or lower deterministic value. Taking the minimum over completions preserves the conclusion. Coupling missing grades to the realization of an assignment would be a different problem.

## What to measure next

The option `--order original` uses the absolute coefficient in J for the originally recorded decision. The default `envelope` uses the largest absolute coefficient among all feasible b for a missing entry. In that case b = 0 is always possible, and b = 1 is possible when at least one vote goes to the slot. Both priorities include the row weight. The option `weight` simply prioritizes row weight. Exact ties use input order then slot order. These rules look at no missing grade. An entry can have a large possible coefficient and still give little information about the minimizing assignment.

The last two analyses of real responses give the first prefix at which each diagnostic and both together are certified along each order. They read only the archived anonymous grades. The first successful prefix is order-specific. It gives an upper bound on the number of additional grades sufficient to establish the result. It provides no general lower bound. All results refer to these finite workloads, separately for each menu and reader.
