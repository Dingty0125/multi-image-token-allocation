# Which of the gains remain out of reach?

The [two-page experiment](FETCH.md) produces 21 responses on each of 2,393 inputs. Suppose a reader may choose among the 18 actions that reuse stored visual features. Could it recover every improvement made by fetching 144 additional features? We give this selector access to the references. This choice in hindsight measures the most any per-input rule could obtain from that finite set of responses.

## Recompute the bounds

Use Python 3.11 or 3.12 from the reconstruction directory. The first two analyses require NumPy. The independent witness check uses only the standard library. Use unused file names for the outputs.

```sh
python -BS -m unittest discover -s tests -p 'test_missed_credit.py'
python -m analysis.fetch_application --output reader.json
python -m analysis.missed_credit --output bounds.json
python -BS -m analysis.verify_credit bounds.json reader.json
```

If you have already generated a report with `analysis.fetch_application`, use its path instead of `reader.json` and skip the second command. For freshly generated records pass the same directory containing the paired scan and answer files to both bounds commands with `--data` and supply the matching reader report as described in [the input guide](FETCH.md). The files under `data/transfer` are the inputs for this paper.

## What the entries mean

The analysis uses the top-ranked page and runner-up in their original order. Page labels and answer grades do not select these pages. The same physical input may have multiple target records. Score each record before averaging. For exact match, first convert each credit to an indicator of full credit. Record-level grades and flags are saved. Calculate the mean of the grades per input and action in binary64, then use exact fractions for optimization and witness checks. The comparisons with the earlier floating-point summaries use a tolerance of 1e-12.

Let b and o be the balanced and fetched credits. Let r be the best of the 17 other reuse settings, so that z = max(b,r) is the best of all 18. Write g = max(o−b,0) for gross gain and l = max(o−z,0) for missed gain. The covered amount is g−l = max(min(o,r)−b,0). Average using the original weights in [the scan comparison](CENSUS.md) to obtain G and L. No credit above o on another question counts toward covering this gain.

This retrospective analysis follows inspection of the earlier comparisons. It adds no resampling or test. Each panel has four grading variants, each with three settings. Fixed holds all measured grades unchanged. First permits any credit in [0,1] on a first-token tie or a true cap. Any includes all generation steps. A stop token at step 32 is a stop. Each flagged call has one value across its uses, including in the maximum. The box holds unflagged responses fixed. Such responses can still vary when the execution changes.

| Field | Meaning |
|---|---|
| `inputs` | Number of distinct inputs, including those with several target records |
| `forced`, `full` | Inputs where O beats all 18 reuse choices for every allowed regrading, and the subset with credit 1 against 0 |
| `lead_min`, `lead_max` | Bounds on the mean of z−o |
| `G_min`, `L_min` | Lowest possible gross gain and missed credit |
| `covered` | Smallest and largest G−L, computed directly |
| `joint` | Strictly positive minimum mean lead and strictly positive minimum missed credit |
| `majority` | Range of 2L−G, also checked against the earlier stress calculation for study ANLS |
| `share` | Smallest and largest L/G, with witnesses, or null if G can be zero |

Values are in credit units. Multiply by 100 for points or percentages. The minima for different objectives are separate. In particular, subtracting the two minima for G and L need not give either end of the covered range. To minimize coverage, use the smallest o and r with the largest b. To maximize it, reverse those three choices.

## Checking the ratios

For any proposed fraction t the identity L−tG = G(L/G−t) holds at positive G. At the minimum ratio, the smallest possible left side is zero. At the maximum ratio the largest is zero. Each is attainable and both are unique roots if G has a positive lower bound. For a fixed ratio each input can be optimized independently. The main program tries vertices of the ordered intervals and iterates over attained ratios. The verifier instead solves for one variable by projection and compares both endpoints of the other variable.

A witness string has one base-36 character per physical input. Divide its value by six. The quotient and remainder index o and b respectively in the list of lower and upper endpoints for o, b and r in that order. Set any other free reuse score to one for the minimum ratio and zero for the maximum. The verifier recovers these assignments, checks each input's extremum, recomputes G and L, and independently checks that the appropriate optimum is zero.

On the 1,918 MP inputs, 72 strict deficits survive the Any rule with study ANLS. Of these, 27 are full deficits. On the 475 external inputs the counts are five and two. The lower bound for the reuse menu's mean lead stays positive only on MP under that rule and grading convention. These results concern the exact recorded menu and a fixed table of grades. They cannot tell us which additional transformations might recover the missing gains.
