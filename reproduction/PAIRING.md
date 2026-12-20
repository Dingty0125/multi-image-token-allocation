# The range of scores over possible pairings

[The arrival experiment](ARRIVALS.md) compares two specific ways questions may arrive. The calculation here asks how far the score *could* move over all admissible matchings, holding fixed a set of questions, a selector, a reader and its allocation menu. A second [four-request calculation](FOUR_REQUESTS.md) measures variation under a uniform matching.

## An example with identical averages

Four questions a, b, c, d have long choices 0, 0, 0, 1. Each question earns one when its own choice is used. Consider two possible tables of credit for favoring the opposite slot.

| Table | a | b | c | d | Self | Uniform other question | Uniform slot | Uniform pairing | Attainable paired mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I | 0.5 | 0.5 | 0.5 | 0 | 1 | 0.625 | 0.6875 | 0.8125 | 0.8125 |
| II | 0 | 0.5 | 1 | 0 | 1 | 0.625 | 0.6875 | 0.8125 | 0.75–0.875 |

In each pair, choose the supplier uniformly and use its slot on both questions. Two questions drawn from a, b, c always agree on the slot. The score changes only in the pair containing d. In Table II the score of the four requests crosses a fixed alternative at 0.8 as d's partner changes. Table I never crosses. Even the four identical averages in the table and the full selector predictions cannot identify this distinction. These credits are a mathematical example.

## Permitted schedules

There are n distinct inputs to one gallery. For odd n, first draw one uniformly at random as a singleton. For each possible singleton choose any distribution on perfect matchings of the remaining inputs. When n is even there is no singleton draw. Given that entire matching, each pair gives either question probability one half of supplying its long preview decision. Supplier coins across pairs may be dependent. Integrate over the coin outcomes. Use the same matching for both orders of the constructed displays.

Marginal supplier fairness alone is insufficient. Consider long choices 0, 0, 1, 1, own scores 1, 0, 1, 0 and opposite scores 0, 1, 0, 1. Every conditionally fair partition gives 0.5. Instead mix the directed pairings (b→c, d→a) and (a→b, c→d) equally. Every question supplies half the time, but the matching reveals its suppliers. The resulting score is 0.25. It lies outside the allowed class.

On a pair use one long preview and two oriented answers. A singleton uses its own short preview and one oriented answer. Every schedule spends 576n visual appearances. The expected selector text stays fixed. No prior answer changes a later decoder prompt. This setting excludes history-dependent conversations.

## Exact endpoints

Let h(i) designate the slot chosen by i's long preview and g(i,t) the credit of answering i when slot t is favored. Write c(i) = g(i,h(i)). Define an undirected edge by the *sum* of the expected grades of two questions.

    e(i,j) = [c(i) + c(j) + g(i,h(j)) + g(j,h(i))] / 2.

Average across the two display orders before optimizing a shared pairing. On any even remaining subset choose the lowest remaining question and try each other question as its partner. Add the edge value to the optimum on the remaining subset. The empty matching contributes zero. This recurrence is exact since the branches partition the possible matchings. For odd n, add the singleton short score, divide by n and average the optima over the n singleton choices. The resulting L and U are attainable lower and upper expected scores. Every intervening mean is possible by randomizing between these schedules. Each reader, menu, grade and gallery can have its own extreme witnesses. Attainment is an offline statement using the complete graded table. No arrival frequency or online method follows from it.

**Two slots on one display.** Let d(i) = c(i) − g(i,1−h(i)). The loss of pairing i and j relative to two own choices is zero for equal choices. For different choices the loss is [d(i)+d(j)]/2, which may be negative. If there are n0 and n1 questions choosing the two sides, the number k of different-choice pairs satisfies

    0 ≤ k ≤ min(n0,n1),    n0−k and n1−k both even.

Every selection of k endpoints on each side works. Pair those endpoints across sides, then complete the within-side matchings. For a fixed k, the k largest losses on each side minimize the score and the k smallest maximize it. Sorting once per side and scanning feasible prefix sums gives both endpoints in O(n log n) for a fixed singleton or an even set. The implementation handles an odd gallery by solving separately for each possible singleton. It verifies the sort against the unrestricted recurrence. The two-display coupling uses the unrestricted recurrence directly.

For n ≤ 3 there is only one conditional matching given each singleton choice. Agreement of all long choices on each display also forces zero width. The expected grade of each paired request can change by at most one half under a switch of partners, since each request supplies itself half the time. Thus the width is at most 1/2 for even n and (n−1)/(2n) for odd n. Two questions choosing each side, each earning credit one only on its chosen side, attain the even bound.

The [solver](analysis/pairing_bounds.py) represents the recorded binary64 credits exactly on a common power-of-two denominator and uses integers in the optimization. Each witness covers every remaining request exactly once. Tied objectives in the two-slot sort use the smallest feasible cross count, then input indices to order equal losses. Selected endpoints pair in index order. The general recurrence uses lexicographic pair order. These choices can affect reported generation lengths. Width is calculated before rounding the two endpoints.

## Controls and aggregation

Write s = 1/n when n is odd and 0 otherwise. C is the mean under own long choices, O is the mean under another question sampled uniformly without self-pairing and Short uses own short choices. Let B(k) denote a balanced read with k visual positions. Use gallery means. The four comparators are invariant to the matching after averaging the random draws.

| Quantity | Expected score on a gallery |
|---|---|
| Uniform pairing | (1−s)(C + O)/2 + s Short for n ≥ 2 |
| Balanced | B(576) |
| Short | Short |
| Widen | (1−s)[B(384)+B(768)]/2 + s B(576) |
| Discard | (1−s)[C+B(384)]/2 + s Short |

Under uniform pairing each nonsingleton has a uniformly random distinct partner. For a constructed quartet, uniform equals (H+M1+M2)/3, where M1 and M2 are the two mixed matchings. The overall maximum of the three fixed means cannot exceed the mean of their local maxima. Report the difference explicitly. Every control spends 576n. These controls have a per-pair budget. The single-preview experiment uses a different gallery-wide budget.

The [grade calculation](analysis/pairing_laws.py) averages across reference records for one answer before matching, using separate exact-agreement indicators per reference. Sample sensitivity frees a tied or capped physical call to an arbitrary grade in [0,1]. For Balanced and Widen, oriented-answer coefficients in each difference are nonnegative and balanced ones nonpositive. For Short, the selected short slot already has probability one in the comparator, so its difference coefficient is nonpositive for every pairing. For Discard the singleton and first answer cancel. Thus a common adverse corner exists for every matching against each individual comparator. Reoptimize both endpoints at that corner and at the opposite one. The same reasoning applies to either flag set. These single-comparison bounds do not give a sharp range for the width itself or a joint crossing claim under a common change of grades.

The primary contrasts are each endpoint minus each control, eight per cell. The [inference program](analysis/pairing_range.py) optimizes within each eligible gallery and then aggregates. It uses the component weights and eligibility in [the primary experiment](ARRIVALS.md). There are 48 simultaneous comparisons per cohort and grade, based on 10,000 intact resamples with seeds 261282, 261283 and 261284 for two, three and constructed displays. A positive lower limit on L minus a fixed competitor supports a robust preference for sharing in that mean. A negative upper limit on U minus that competitor supports the opposite. A negative upper limit on the L gap and a positive lower limit on the U gap show the optimized mean range spans the comparator. This is separate from a reversal between two prespecified partitions. A mean crossing need not hold in every gallery.

## Recompute

~~~sh
python -m unittest discover -s tests -p 'test_pairing*.py'
python -m analysis.pairing_range double --out range-two.json
python -m analysis.pairing_range triple --out range-three.json
python -m analysis.pairing_range window --out range-paired.json
~~~

Use the same grade files as [the arrival analysis](ARRIVALS.md). For newly rebuilt grades add `--data work/graded`. The output contains the complete schedules for each possible singleton in `panels.default.score.schedules`. Reconstruct a witness by taking the indicated zero-based pairs on both displays, using both supplier directions with equal weights. Compare the resulting mean to `levels.lower` or `levels.upper`. The per-cell `details` tables include all size strata, finite crossings and the width. The `inference` table contains the per-unit numerators and denominators, intervals and decisions. Work and generation charges for a constructed case count both physical displays.
