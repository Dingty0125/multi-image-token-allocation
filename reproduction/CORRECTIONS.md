# Ten ways to weight one retained set

This diagnostic adapts weight components, including global and per-pool count correction and nearest-key positive compensation. It does not reproduce an entire outside pruning pipeline. The visual features, order, positions and reader prefix stay fixed over these ten suffix calls. Actual attention still depends on query and key contents. The evaluation includes all predictions, including errors.

On photos and receipts, use the selector of the reader under test, with 252 and 36 positions and an explicit cue. On paired ChartQA questions use the observed early attention ranking, half of all sites, and two orders. Guard each pool with at least one site and record any change to a degenerate mask. All columns start weighting at the first question token and continue through decoding.

Let N be the original number per image, K the number of survivors and q the surviving count on a given image. For a positive shape v on a pool, assign each key a coefficient proportional to v, such that the sum in that pool equals its stated allocation. Add the logarithm of this coefficient to its attention logits. For a single global pool normalize over the whole retained set.

| Code | Total | Per-image fraction | Shape |
|---|---|---|---|
| O | K | q/K | uniform |
| C | K | 1/2 | uniform |
| G | 2N | q/K | uniform |
| P | 2N | 1/2 | uniform |
| S | 2N | induced by shape | global assignment |
| SQ | 2N | q/K | global assignment |
| SP | 2N | 1/2 | global assignment |
| L | 2N | induced by shape | same-image assignment |
| LQ | 2N | q/K | same-image assignment |
| LP | 2N | 1/2 | same-image assignment |

For the global assignment, each dropped vector is assigned to its most cosine-similar retained vector in the whole pair. The local version restricts candidates to the same image. Start each retained weight at one, then add each assigned positive similarity. Negative similarities contribute zero. The decoder receives no dropped vectors.

Run from the code root with the relevant public indexes and dependencies prepared. The first command only prints the GPU plan. Use the explicit execution option on the prepared host. The analysis without `--graded` reads bundled results.

```sh
python -m rerun.jobs u2heval3 u2ceval3 u2qtest3
python -m rerun.corrections u2heval3 u2ceval3 u2qtest3
python -m analysis.corrections u2heval3 u2ceval3 u2qtest3 --graded work/graded
```

Each analysis preserves its complete pairs and both displays. In each 24-comparison family there are 12 signed differences on each of two outcomes, listed in `analysis.corrections.DIFF`. For charts the outcomes are average accuracy and the difference in accuracy when the correct source comes second vs first. For photos and receipts use accuracy and the frequency of correct responses minus responses matching the competing label. Intervals use 10,000 paired bootstrap draws with seed 261216 and the maximum absolute standardized deviation. Exact pair sign flips with Holm adjustment are a sensitivity. The strict score, cross-image mapping rates, induced source sums, generation flags and historical disagreements are descriptive. Report a reduced order gap and an accuracy change separately.
