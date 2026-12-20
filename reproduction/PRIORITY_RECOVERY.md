# What happens when the two ranking rules trade places?

From the root of this package run

```sh
python -m analysis.priority_recovery
python -m unittest discover -s tests -p test_priority_recovery.py
```

The main data are the [mixed priority recordings](MIXED.md) on 186 receipt pairs and 1,488 questions. The original 3B preview supplies a preferred image, including its 16 errors. S sorts visual sites by the reader's saliency scores. G follows a greedy spatial coverage order, starting at the center and preferring the farthest point from the current set. The two letters give the rule for the preferred image first, then the other image. SG and GS use the same two rules, applied to opposite sources. Their balanced reading B already depends on the preview decision. Within a ranking pair the [four readings](PORTABLE.md) use the same lists. Changing which image gets S can change the content of all four prefixes.

Use the split recordings for the full four-action comparison. With both images encoded jointly, the absolute widths are 96 and 384 after selection. Read the lower width at totals 384 and 96. Both comparisons use a single larger-width run at total 384. The earlier [ordinary-read checks](MIXED.md) quantify direct versus split disagreement, including the first failed development criterion on 7B. Results are specific to the recorded layout. For a separate check, `spatial_separate` gives points from the [spatial executions](GEOMETRIC.md). Those use the same absolute counts. The other reader family uses a different grid, tokenizer, processor and reader. These measurements are not additional draws for the main family.

## What is estimated?

H is the signed advantage M minus C on B failures recovered by O, divided by all 1,488 requests. More precisely, count M-only recoveries, subtract C-only recoveries, and divide. H can increase and remain negative. The conditional quantity R divides H by the gain fraction instead. The program reports level counts and the full signed change as well as its two parts. Shared tracks the same gains across the two widths of a particular ranking pair. The remainder comes from entering and leaving gains. In a contrast of two ranking pairs, the respective shared sets need not contain the same requests.

For the predicted image, the main effect of S relative to G is (SS + SG − GS − GG)/2. For the other it is (SS − SG + GS − GG)/2. Their difference is **SG − GS**. The interaction is SS − SG − GS + GG. These expressions are evaluated on H at each distinct width and total and on the two changes. Replacing one choice while holding the partner fixed is a within-run intervention. The absolute distinction between saliency and spatial coverage need not carry across implementations.

## Statistical checks

All tests here are exploratory. Existing score contrasts motivated the first family. Results from that family motivated the second. Use the same resampled groups for both readers and all compared quantities in a family. Keep pairs of eight requests intact. For each grade use 100,000 paired bootstrap draws with PCG64 seed 261330. The 95% critical value is the inverse empirical CDF of the largest absolute centered deviation standardized by the exact bootstrap SD of the mean across groups. Ratios use paired linearization for the SD only. Recompute the ratios in each draw, assigning infinite deviation for a zero denominator.

* The 100 primary coordinates combine two readers, five terms and ten contrasts. The five terms are the three levels and two endpoint changes. The ten contrasts are four assignments, three differences from SS, two main effects and one interaction. Integer numerators are twice the signed counts, including for effects averaged over the other image. The stored denominator is 2,976.
* The 64 secondary coordinates compare two readers under two schedules. Each has three changes for each of four ranking assignments, giving twelve. These are the shared contribution, the remainder and the change in R. The final four are SG minus GS on these three quantities and on the change in H.

Intervals refer only to their own retrospective family. Independently of resampling, the program varies the grades of capped calls or calls with a tie at any recorded generation step. It recomputes membership in the gain set. Bounds apply to single contrasts with each distinct recording free, using opposite extrema on terms whose coefficients have opposite signs. The same measured cell enters once with its net coefficient. This accounts for the cancellation in the SG minus GS swap. It gives a sample bound on the recorded calls. Numerical changes outside the recorded flags and shifts in prediction or test data are outside the check. The comparison has no training phase and does not use annotations to choose the preferred image. Its effects on H and R are different from changes in overall answer accuracy.
