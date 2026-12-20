# When two charts trade places

## Constructed ChartQA pairs

Each unmodified test question and answer originally comes with one chart. Add a second chart and present both orders. The source is the chart with the annotation. The partner can contain a plausible answer. The test requires neither distinct plausible answers nor a unique supporting chart.

The pairing code removes the image shared with development. It requires two differently worded questions per chart after normalization and selects one question pair by hash. Match charts by grid size, dropping each unmatched remainder. Take the earlier row of each selected question pair. The result has 399 pairs of charts, 798 distinct charts and 798 records with 783 distinct question strings. The source partition has 1,250 records for each origin. Here 603 are human and 195 generated. Of the selected question pairs, 61 have mixed origins. In these cases the earlier row is always human. This sampling changes the question mix.

## Early probe

Each chart has N visual positions before compression. In `obtest3` use first-layer attention scores over the two charts jointly to keep N positions. The controls require at least one site per chart. No early-probe case required a floor. Read retained sites in display order with original positions.

* O keeps the selected sites and uses unit factors. C has identical sites with nominal coefficient sum N/2 per chart. RD keeps those sites and exchanges the two sums of O.
* B takes N/2 positions from each chart using the same local priorities with unit factors. M uses the B sites with the source sums observed in O.
* O and C use one controlled execution path with identical prefix states. Check numerical variability against the ordinary read on the same sites (`plainD`) and the earlier run (`hist`). Dense keeps both charts intact.

The order gap is the grade with the source second minus its grade with the source first. The mean weights both orders equally. For a binary grade the minimum requires both orders correct. Use relaxed scoring with five percent relative tolerance on nonzero numeric references, and trimmed case-folded string equality as a sensitivity test. Resample the 399 whole chart pairs 10,000 times, keeping both questions and displays together. The early comparisons form a family of 12 per grade. Add `--json` for unrounded numbers.

```sh
python -m analysis.orders obtest3 --inference
python -m analysis.orders obtest3 --inference --field exact
python -m analysis.slot_effects obtest3
python -m analysis.slot_effects obtest3 --exact
python -m analysis.chart_switches
python -m analysis.chart_origin obtest3
python -m analysis.chart_origin obtest3 --exact
```

The exploratory 45-contrast family compares three support sets. D is the original selection, E takes equal counts by the same ordering and V uses equal counts by vision saliency. Each set is held fixed when the observed sums are exchanged. The switch report matches the same question across all three masks and counts moves from second-only correct to first-only correct, as well as the reverse. It separately counts questions with both orders right under O and B, using both controlled and ordinary execution.

The exploratory origin analysis measures the gap for O and C, the difference of these gaps, the mean for O, and changes in the mean and minimum from O to C and O to B. Report all eight contrasts for human and generated questions and their eight human-minus-generated differences. In each draw recompute the number of records of each type. All 24 contrasts form one simultaneous family per grade using seed 270104. The two strata differ in other respects, including initial performance.

The file `data/chart_origin.json.gz` contains two indicators per group, one for human and zero for generated, ordered by the source field `iteration`. It also records the grid size and aggregate counts. Origin labels are read after inference. See the [schema](SCHEMA.md) for the display grades and overlaps.

## Reconstruct the data

Follow the [inference guide](RERUN.md) for prerequisites and cache structure. Inspect the plan and check the development run before the test. The last two commands require local ChartQA assets and archived outputs. The identity flag compares with the bundled measurements. A fresh run can have numerical differences.

```sh
python -m rerun.jobs obsm3 obtest3
python -m rerun.jobs obsm3 --run
python -m rerun.jobs obtest3 --run
python -m rerun.orders obtest3 --require-identical
python -m rerun.chart_origin --require-identical
```
