# Which errors should a replacement still correct?

Take the eight [photo readings](HARD_ALLOCATION.md) on the 3,132 evaluation requests. These two analyses use their existing grades. Run in this directory with Python 3.11 or 3.12. The two commands use only the standard library.

~~~sh
python -BS -m analysis.reference_choice
python -BS -m analysis.reference_prices
~~~

The first comparison holds two candidates fixed. Keep beats 101 by 14 overall. Restrict attention to the questions the incumbent fixes over the equal split B. With O as incumbent the margin is −58. With X it is +10. The 357 corrections in common contribute −58 in both cases. The 34 leaving contribute zero. The 319 entering add 68. The shift and the initial deficit pass both checks. The positive margin of ten remains uncertain. Use the three intervals in this family for this comparison.

## How much should each correction count?

Give every ordinary success one point and every success on a protected question a total of w points. The list of protected questions depends on the incumbent and B, never on a challenger's grades. Against incumbent R, a challenger with D additional hits and L missed protections leads by D − (w − 1)L. This is a scoring convention. An incumbent enjoys a built-in advantage on its own fixes. No deployment cost or label-free selection rule is inferred.

In the second command, use `prices` for the two menus of eight. `recorded` uses the original grades. `lower` and `upper` minimize and maximize the incumbent's break-even price over calls with an active top tie or a cap. Change all grade occurrences for that request together. Both B and the incumbent can change, so rebuild membership each time. Favoring the incumbent on all free grades and disfavoring all other readings reduces D and increases L for every challenger. Reversing the assignment gives the other endpoint. The same single assignment works for all seven challengers **for that incumbent**.

| Protected corrections | Number | Price to tie or beat all rivals | Lowest | Highest |
|---|---:|---:|---:|---:|
| O over B | 391 | 34/3 | 304/53 | 387/22 |
| X over B | 676 | 10/7 | 1 | 107/30 |

The endpoints bracket four and five. These prices were selected after seeing the data. At four, Hard leads O by 310 − 3 × 30 = 220 while X leads Hard by 3 × 49 − 21 = 126, each with its own incumbent's corrections protected. At every price in [4,5], Hard beats O on the O list, and X beats all seven on the X list. The O comparison only establishes that O loses to at least one rival.

## Check the two sources of uncertainty separately

Under separate regrading, even the closest advantages across this interval are at least 39 on the O comparison and 13 on the X comparisons. For the recorded grades, resample each of Single, Two cues and U independently, drawing 157, 226 and 174 complete pairs with replacement, respectively. The integer `total` gives the size of the ordered sample space. For each comparison `nonpositive` counts outcomes at or below zero at the endpoint least favorable to the proposed winner. The sum of the eight fractions bounds the probability of any failure over the whole interval under this resampling law. The conservative joint fraction exceeds 99.998%. This refers to the observed panels and weights. It leaves out selection of this analysis, new images, other readers and deployment costs.

## What happens if both checks are combined?

At price four, set every flagged X grade to zero and every other flagged grade to one, including the baseline. Rebuild the protected list. X still leads Hard by 13 points, but now 32.77% of stratified whole-pair resamples give a tie or loss. This example shows why the two checks above are distinct. To reproduce it, start Python in the reproduction directory and run the following snippet.

~~~python
from analysis import reference_prices as p
from fractions import Fraction
rows = [r for r in p.rows(p.read(p.DATA)) if r.tag in p.PANELS]
g = [p.extreme(r.y, r.flags, p.X, 1) for r in rows]
t = p.margin(rows, g, p.X, p.H, 4, -1)
print(t["net"], float(Fraction(t["nonpositive"], p.TOTAL)))
~~~

See the paper's appendices Z.12 and Z.13 for the two tables of comparisons, the two price tables and the scoring convention. For a different comparison that uses a fixed replacement and different arithmetic, see [shared improvement](SHARED_IMPROVEMENT.md).
