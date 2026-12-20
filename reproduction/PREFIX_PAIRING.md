# What stays the same when we compare the controls differently?

The same four readings on a corrected question support two comparisons. Within each, the prediction, rankings, question and answer rule are fixed. The controls differ in their retained sites and in how much nominal weight they assign each image from the question onward.

At the native total, write the predicted image first. In the 7B photo runs the two possible splits are (144, 144) and (252, 36). At prefix queries with all image keys in view, the sums of the per-key multipliers equal the assigned totals when the offset is on. With the offset off, the sums equal the retained counts.

| Reading | Sites | P prefix sums | Q prefix sums | Question sums |
| --- | ---: | ---: | ---: | ---: |
| M | 144, 144 | 252, 36 | 144, 144 | 252, 36 |
| C | 252, 36 | 144, 144 | 252, 36 | 144, 144 |

- To hold the **mask** fixed, compare M and C under P, then both under Q.
- To match the **nominal image totals in the prefix**, compare M under P with C under Q, then M under Q with C under P. This matches the skewed split first, then the balanced split.

The full image totals describe a rule. At an earlier query, an image with a fraction of its keys visible contributes that fraction of its own full total. The fractions can differ between arms. The sites, contextual states and actual softmax weights need not agree. In the [four-mask comparison](PREFIX_ROLES.md) V pairs with D to match the nominal profile separately for visual and delimiter queries.

## Run a paired example

Use Python 3.11 or 3.12 in this directory. Pick unused file names in a fresh local directory. The three commands that use Python need only the standard library.

```sh
mkdir pairing-example
python -BS onset_example.py --photos familiar --export P > pairing-example/P.csv
python -BS onset_example.py --photos familiar --export Q > pairing-example/Q.csv
python -BS prefix_pairing.py pairing-example/P.csv pairing-example/Q.csv --exact
```

Replace `familiar` in both export commands with `single` to check the second panel, or use `--pages 7B` or `--pages Smol` in place of `--photos familiar`. Use two files from the [query-role export](PREFIX_ROLES.md) with the same layout for the later study. Do not compare grades from different batch sizes. Check the external protocol yourself when supplying new inputs. The CSVs establish alignment of recorded grades. They cannot validate a model's attention mask.

Both files use the seven fields `group,request,width,B,M,C,O`, as in [the four-grade audit](recovery_audit.py). Each represents a single width. IDs and group membership must match across files and both B and O grades must agree for each request. Include every request, including those with no gain. Use finite decimal grades on [0, 1]. All calculations use rational arithmetic. The option `--exact` gives rational values as strings.

## Read the output

All masses below use **points over the full panel**. Average within each group, then equally over groups and multiply by 100. With equal group sizes and binary grades, multiplying by the number of requests and dividing by 100 recovers counts. Never scale a document result this way.

- `common` compares M and C in the first file, then in the second. `crossed` exchanges the two C columns within each request. In each case `first` and `second` report M minus C only on gain credit. `overall` includes the same differences on all answers with no gain restriction.
- `a` is the increase for M going from first to second, and `b` the increase for C going from second to first, both on gain credit. The same-mask shift is a + b. The crossed shift is a − b.
- Each `matrix` has first states as rows, second states as columns, in the order neither, C alone, M alone, both. A forward switch goes from C alone to M alone. After exchange a forward switch becomes a transition from neither to both. A reverse switch becomes both to neither. Partial credit is integrated at common thresholds.
- `movement` counts each changed state once, including simultaneous changes in both success bits. It is identical in the two matrices. `group_lower` is the [lower bound from two totals per group](MOVEMENT.md). For each threshold, movement equals half the sum of the absolute values of the two shifts at that threshold. Taking the magnitudes only after summing the shifts within a group gives a lower bound.

| Paired photo panel | Gain count | Same mask | Matched totals | Matched totals overall | Movement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 131 | −59 to +40 | −11 to −8 | +117 to +68 | 92 |
| Single | 87 | −45 to +23 | −8 to −14 | +67 to +23 | 61 |

These are the 18-row comparisons. The 22-row study uses fresh anchors, and Single gains one additional correction. In its mixed-mask comparison, the two ways of matching nominal image totals yield +10 and −2 on Familiar. Holding those totals equal across arms does not generally imply a stable leader.

## Recompute the uncertainty analysis

With NumPy installed, run `python -B -m analysis.prefix_balance` here to regenerate fourteen panel and mask combinations and a separate retrospective family of fourteen intervals. From the archive root, `python checks/estimates.py prefix-balance` checks all fields. The two four-mask executions are order checks on each panel, never independent replications.

On each 18-row panel the family includes a, b, two crossed gain levels, their difference and two crossed overall levels. Resample pairs with replacement, including pairs without gains. Share each draw across all seven contrasts in a panel. Use 100,000 draws in panel order Familiar, Single with NumPy PCG64 seed 261435. Each draw uses a 64-bit integer index per pair. Studentize around the observed value with the sample standard deviation of the draws. Use rank 95,000 of the maximum absolute standardized deviation over all nonconstant columns. A constant receives no interval. No limits for this analysis are transferred to other layouts. The original six same-mask terms in [the paired test](PHOTO_MATCH.md) retain their own family.

The paired counts were known when this precision analysis was specified. Nominal limits omit that selection and dependence beyond pairs. In a separate fixed-input calculation, allow either grade on each call reaching an active top tie or failing to stop within 24 decisions. Keep the two copies of each anchor equal, reevaluate eligibility and bound each term separately. These ranges describe allowed grade changes on fixed inputs. The crossed recovery intervals span zero on both panels. They do not establish equal control performance.
