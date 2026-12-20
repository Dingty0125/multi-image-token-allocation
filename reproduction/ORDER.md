# Who supplies the visual information first?

A two-question session is a pair of distinct requests on the same image display. The first request selects what is shared. Each answer uses its own question with **no generated answer history**. In this audit every question is equally likely to be first and equally likely to be second. This controls question frequencies in each role without making a fair coin compulsory when any specific two questions meet.

## Check a score matrix

Run the following from this directory with Python 3.11 or newer. The generic matrix tool uses only the standard library. Leave assertions enabled. A row of the table names the first question and a column the second question. The entries are **grades on the second question**. The separate own list holds first grades. Use null or any finite value for an unused diagonal. Quoted fractions are exact. Floating point inputs denote the actual recorded binary64 values.

```sh
python -m analysis.order_effects example-order.json
```

In the example all own grades are zero. The three directed requests 0→1, 1→2 and 2→0 give second grades one. Their reversals give zero. Each question appears once in each position. The difference in mean scores over the two answers is one half, even though every unordered pair has the same probability. The output includes an exact scale, prices, workloads, the five two-answer means and their second grades.

## Reproduce the fixed tables

Use the environment in [requirements-analysis.txt](requirements-analysis.txt) and run from this directory. Save results to new paths. CPU replay uses only anonymized grades, actions and display structure. No answer text, images, checkpoint or optimizer is needed for verification.

```sh
python -m unittest discover -s tests -p 'test_order_*.py'
python -m analysis.order_inputs double --out two.json --certificates two-prices.json.gz
python -m analysis.order_inputs triple --out three.json --certificates three-prices.json.gz
python -m analysis.order_inputs window --out window.json --certificates window-prices.json.gz
python -m analysis.order_inputs locations --out rank.json
python -m analysis.order_inputs answers-mp --out pair-mp.json
python -m analysis.order_inputs answers-external --out pair-external.json
python -m analysis.order_matched --out typed.json --exact typed-exact.json.gz
```

Use [requirements-search.txt](requirements-search.txt) only to find a fresh common proposal with `python -m analysis.order_search alternative.json`. The verifier reads [the archived proposal](data/order-prices.json) by default. An alternative may give different orientations or different exposure of unstable calls at the same optimum. It can be checked without overwriting anything.

```python
import json
from pathlib import Path
from analysis import order_types as t
book = t.read()
for kind,proposal in json.loads(Path('alternative.json').read_bytes()).items():
    result = t.verify(book,proposal,common=kind=='common')
    print(kind,result['verdict'],float(result['lower']),float(result['upper']))
```

The named panel argument also supports the following complete inputs. Use the corresponding study to build its anonymous data first.

| Panel | Visual program | Fixed controls |
|---|---|---|
| double, triple, window | One 384-position gallery preview followed by two independent 384-position reads, 1,152 total | Short uses two 192-position previews. B576 uses two balanced 576-position reads. Widen spends 384 and 768, one per role |
| locations, E | Exchange question-dependent ranks at equal per-page quotas, 768 total | Own ranks and balanced B |
| locations, 10 and 11 | Share the quota supplier, with own ranks in 10 and supplied ranks in 11, 1,152 total | ShortRI uses individual short previews and ranks |
| sessions | One gallery preview and a joint cached reader prefix, 768 total | Wide uses a balanced cached prefix. NewShort uses two short suffix selections on a 192-position visual cache and two fresh 288-position reads |
| bank-window, bank-two | Two isolated 384-position page prefixes. Score once, then read twice using the chosen page | A rescores the prefixes. W uses a balanced joint prefix |
| physical-mp, physical-external | One scan at 192 positions per physical page for annotated top-slot credit | F always gives the first page |
| answers-mp, answers-external | One scan plus two 384-position reads on the selected page | F reads the first page without scanning. C scans twice, once per question |

On full documents F and C are diagnostic controls with different charges. For every recipient the analysis requires the result of using each eligible supplier’s choice. The [complete page census](CENSUS.md) supplies these results directly and includes the prompt lengths. The two-request Uniform score gives equal weight to C and O. The all-recipient Share score in the census assigns the supplier a weight of 1/n. The scores can differ when n exceeds two. The answer ranges compare only to F and C. No generation, tie or length statistic exists on the physical localization task.

Read the underlying studies for [request sets](ARRIVALS.md), [the fair matching law](PAIRING.md), [type counts in the earlier fair law](MATCHED_WORKLOADS.md), [page prefixes](PAGE_BANK.md), [complete documents](DOCUMENTS.md) and [answer coverage](DOCUMENT_ANSWERS.md). The constructed displays have four questions indexed 0011 by source. Both image orders must use the same law. Average their grades inside the optimization. Original displays include every eligible case with two or more distinct inputs and retain the original pre-eligibility group weights, renormalized over the eligible mass. An odd number of questions is allowed. No singleton appears in a session. The old matching mean is reported separately with its own singleton convention.

## Read the certificate

For n requests write N = n(n−1). The mean Y over both answers is half the sum of the own mean C and the second grade O. For a matrix P of ordered probabilities, O is the sum of P times the corresponding grade G, entry by entry. All row and column sums of P equal 1/n.

* **Uniform** uses 1/N on all off-diagonal entries.
* **High and Low** keep the frequency of every unordered pair at 2/N. Use (1+x)/N off the diagonal for High and (1−x)/N for Low, where x is the signed direction array in the certificate. The row sums of x vanish. The two laws reverse each other. On the common integer score scale the attained numerator of the width is the sum over i<j of x times the difference Gij−Gji. It equals the sum of the absolute differences adjusted by price i minus price j. This proves optimality against all fractional flows.
* **Max and Min** allow arbitrary unordered frequencies. Each assignment gives its i-th row probability 1/n at the assigned column, with no fixed points. For Min verify that left plus right prices are no greater than the scaled grade on each allowed edge. For Max use negative scaled grades. Equality holds on the assigned entries. The assignments need not be opposite orientations.

The squared three-question score change is averaged over all triples after reversing their cycles. The four-question measurement compares two different matchings on the same four questions with fair first questions. Its squared change is averaged over all four-sets and matching comparisons. Both are zero when too few requests are available. The reported root mean squares take square roots after aggregation. As a check, remove fitted differences of potentials from the skew part of G and sums of potentials from its symmetric part, omitting the diagonal. For their respective residual mean squares a and b, the two mean squares are na/[3(n−2)] and (n−1)b/[4(n−3)] when defined. The energy share a/(a+b) has no value if both vanish. Equal individual frequencies guarantee one score under every admissible law exactly when both residuals vanish.

## The stronger exposure control

A type contains the source and all four slot choices from the long and short selectors on both displays. X and Y are transposes on each case. They have identical frequencies for every unordered pair and for every ordered pair of types. Within-source edges each have mass p/2. Cross-source edges each have mass (1−p)/4. The p values may be common across cases or may vary between cases.

For the six primary cells individually the displacement is linear in a skew matrix z = X − Y. Its upper profile is piecewise linear, with possible knots at 0, 1/3, 1/2, 1. The program finds every interval where one control lies strictly inside the attainable range. Round brackets exclude ties. A midpoint witness shows the sensitivity for a single pair of schedules. A separate common-law search uses twelve margins, two per cell against Short. The proposal contains rational coordinates and twelve nonnegative prices summing to one. The smallest attained margin gives a lower bound. The weighted sum of margins gives an upper bound after maximizing **the combined objective** within each case. With common p maximize after averaging at the four knots. With separate p average the case maxima. Both bounds are recomputed exactly.

These are outcome-selected, finite sensitivity experiments. In particular, no observation of future question order or claim about an online routing gain is involved. For point sensitivity, merge all uses of the same physical call for each display and recipient before freeing a tied or capped grade. A fixed pair of schedules is used throughout each calculation. The first set frees first-step ties or caps. The second frees any-step ties or caps. The grades of distinct calls may vary independently. See the paper for proofs and scope.
