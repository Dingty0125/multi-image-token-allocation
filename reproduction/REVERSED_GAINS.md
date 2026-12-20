# When the other direction also works

Run from the reproduction directory with NumPy installed.

```sh
python -m analysis.reversed_gains
python -m unittest discover -s tests -p test_reversed_gains.py
```

The first command emits JSON for two grading rules. Each contains all 56 settings in `levels`, the 16 low-to-high comparisons in `paths`, and counts in `summary`. Entries other than integer counts, group support, diagnostics and the resampling cutoff use a scale of 0 to 1 for grades and their natural signed scale for contrasts. Multiply by 100 for points. The `counts` entries give signed units or counts for equal-sized binary groups. A fractional transition measures threshold mass. The `support` entries count groups with positive mass of the specified event.

For the 3B additional receipts, inspect `score.paths.rktrain3.fixed`. The `base` table follows all 149 requests corrected at both widths. On 55, only C succeeds at the lower width and only M at the higher width, among the two controls. The `joint` table excludes corrections where joint reallocation to the other image also succeeds. The `all` table also excludes successes by either isolated control favoring that other image. It retains 123 requests, including 54 forward switches in 37 pairs. For the 7B single-width result use `score.levels.rktrain7.n4`. Under the strongest restriction the 183 corrections become 156. On these, 36 favor M alone, 55 favor C alone, 22 pass both controls and 43 pass neither.

## Seven actions

At each setting, the prediction p from the frozen preview supplies the direction. Keep q = 1−p in the opposite slot. The calls in array order for the flag counts are B, M(p), C(p), O(p), M(q), C(q), O(q). The two directions were measured in the same experiment at 7 to 1. B is identical for both. All seven grades, including every preview mistake, are read from the original [saliency sweeps](RATES.md) and [additional pairs](RECEIPTS.md). The byte digests bind the inputs to their archived order. Request links are defined by that order. The script also replays the selector from the preview and checks the stored group, prediction and target signatures across reader sizes. The direction is fixed before consulting grades.

At threshold t the request is a gain when a < t ≤ O(p). For Base use a = B. For Joint use a = max(B, O(q)). For All use a = max(B, M(q), C(q), O(q)). On these gains compare the two isolated successes M(p) and C(p) at the same threshold. Integrate the results over t in (0,1]. Each group has equal weight, shared equally by its requests. The signed contrast H uses the full denominator. Each successive restriction can only remove mass from a gain cell. Consequently the absolute change in H is bounded by the discarded mass.

For a linked pair of widths, let A₀ and A₁ be the respective gain indicators and d the passing indicator for M(p) minus the one for C(p). Compute the full change A₁d₁−A₀d₀, the contribution A₀A₁(d₁−d₀) on the common gains, and the remainder from entry and exit. A request can leave the restricted set solely because an opposite action starts to succeed. In an All forward switch only C(p) and O(p) pass among seven at low width and only M(p) and O(p) pass at high width. Reverse switches interchange M and C.

## Sensitivity

`H_low` and `H_high` are attainable bounds when any recorded cap or first-token tie can take any grade in [0,1]. For the upper endpoint raise free M(p) to one and lower free C(p) to zero. If M(p) ≥ C(p), lower each free part of a to zero and raise free O(p) to one. Otherwise shrink the gain interval by reversing these latter choices. The multiplier on a gain has one weak sign at all thresholds, so this choice works for the full integral. Mirror the rule for the minimum. Distinct calls at separate widths permit subtraction of opposite extrema for the change.

A forward switch has length equal to the positive part of the minimum of O(p) and C(p) at low and O(p) and M(p) at high, less the maximum of both floors, M(p) at low and C(p) at high. To maximize, raise each free argument of the minimum and lower each free argument of the maximum. They concern disjoint calls. Reverse the choices for the lower bound. These endpoints concern each quantity separately. They give no joint witness across the tables, no guarantee for unrecorded later ties and no bound on the shared contribution. A single flag per physical output is used even when that output appears in several expressions.

The nominal 95% simultaneous intervals cover a family of 144 terms per grade, formed by crossing the 16 paths with all three restrictions and the change, shared and membership terms. The code repeats the whole-group bootstrap and seed of [the original comparisons](PORTABLE.md), with 100,000 draws and an inverse empirical quantile of maximum absolute studentized errors. The scale is the exact empirical-bootstrap standard deviation with all draws centered at the observed mean. Constants enter no maximum and have no interval. Base estimates agree with the original work. Its intervals use this larger family. Intervals describe sampling under the stated grouping assumptions. They do not compare two restrictions or correct for retrospective selection.

The restrictions are computed in hindsight from the recorded answers. At each threshold they remove gains where a specified opposite action succeeds at that same threshold. M(p) and C(p) may still pass. They exclude gains achieved only by following the opposite advice, so they cannot measure the average advantage of a selector. The wider action menu uses a different batch layout. Neither check implies that the surviving intervention was uniquely necessary beyond its measured alternatives.
