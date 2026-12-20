# Expanding one source at a time

Start with the exact priority lists, questions, 3B selection and low and high masks of the [retention sweep](RATES.md) on the three original cohorts. Both readers use the 3B selection. Here the two images grow independently. Let N be 384 for a photograph or receipt and 768 for a page. Keep the total nominal coefficient sum at N. The four physical layouts are as follows. The first letter describes the selected image and the second the other image.

| Layout | Selected | Other | Sites on photos or receipts | Sites on pages |
|---|---:|---:|---:|---:|
| LL | 7N/32 | N/32 | 84 + 12 | 168 + 24 |
| HL | 7N/8 | N/32 | 336 + 12 | 672 + 24 |
| LH | 7N/32 | N/8 | 84 + 48 | 168 + 96 |
| HH | 7N/8 | N/8 | 336 + 48 | 672 + 96 |

At each layout use both equal assigned sums (`even`) and sums favoring the predicted source by a ratio of seven to one (`target`). In the data the latter field is named for the intervention. Its orientation comes from the preview and may be wrong. With a fixed sum, every retained key gets less nominal weight as more keys from the same image are added. More positions can also change the prefix states. This intervention cannot isolate a pure effect of the extra visible detail. The more restrictive visibility test is in [GROWTH.md](GROWTH.md).

## Reading the records

The `data/sides` files contain both orientations even when the preview would choose only one. Each 16-value array is indexed by LL, HL, LH, HH, then displayed slot 0 or 1, then `even` or `target`. The eight historical comparisons are LL and HH in that order. `tie` includes all steps through stopping in the new execution. The older archive stores only the initial gap. `different` records a difference in text at a historical anchor.

For each weighting choice report HH minus LL, four one-side increments, the interaction HH − HL − LH + LL, and each side's mean increment over the two possible orders. The means sum to HH minus LL. The last three contrasts subtract the equal-weight changes from the corresponding changes with unequal weights. These are the joint increment and the two mean increments. The family has 19 contrasts per task and 57 per reader and scoring rule. It uses 10,000 draws, a seed of 261216 split by task and the maximum absolute standardized bootstrap deviation. Paired sign and sign-flip tests use Holm adjustment within the 57. The annotated-direction analysis uses the known slot after prediction and is diagnostic. Subset analyses retain the predicted direction and isolate preview hits or misses.

```sh
python -m analysis.sides --model 3 --joint
python -m analysis.sides --model 7 --joint
python -m analysis.sides --model 3 --joint --exact
python -m analysis.sides --model 7 --joint --exact
python -m analysis.sides --model 3 --joint --annotated
python -m analysis.sides --model 7 --joint --annotated
python -m analysis.sides --model 3 --subset miss
python -m analysis.sides --model 7 --subset hit
```

The joint commands require all three panels for the named reader. Without `--joint` the command prints point estimates for the available panels. The development blocks use a single image pair or a single document component and supply additional direct and permutation checks. Keep them outside the estimates.

## Contributions of correct and incorrect selections

Subset averages can change the weight of a document. To retain the original denominator, give zero to the increment on any question outside the subset and take the usual within-component average followed by the mean across components. The contributions of matching and mismatching choices then add up to the full increment. A hit means agreement with the reference slot. It does not imply that the other page lacks useful evidence. The assignment used in both summands is always the predicted one.

For each nominal allocation, report the other image's increment at the two selected counts and their mean. Compare those means between the two allocations. Each of these seven differences has a total and two contributions, giving 63 simultaneous comparisons across three tasks per reader and grade. This exploratory breakdown followed the 3B estimates. It uses the same component sampling as the 57 original contrasts. The optional million-draw check uses the exact conditional standard deviation of each bootstrap mean and lists any changes in interval signs. At the high selected count, the uncertainty bounds replace every score affected by truncation or any tied decoding step with an arbitrary value from zero to one. These are deterministic ranges within the observed sample.

```sh
python -m analysis.side_parts --model 3 --precision
python -m analysis.side_parts --model 7 --precision
python -m analysis.side_parts --model 3 --precision --exact
python -m analysis.side_parts --model 7 --precision --exact
```

## Reconstructing the grades

After [preparing the assets](RERUN.md), request the plan and run the appropriate development targets before the full panels. Add `--run` to a job command to execute it. The last lines assume that the corresponding outputs are present.

```sh
python -m rerun.jobs sdhsm3 sdcsm3 sddsm3 sdhsm7 sdcsm7 sddsm7
python -m rerun.jobs sdheval3 sdceval3 sddeval3 sdheval7 sdceval7 sddeval7
python -m rerun.sides sdhsm3 sdcsm3 sddsm3 sdhsm7 sdcsm7 sddsm7
python -m rerun.sides sdheval3 sdceval3 sddeval3 sdheval7 sdceval7 sddeval7
```

The regrader checks the sorted masks, historical endpoint identities, prompt and position digests, prefix lengths, generation limits and cache sizes. The `--require-identical` option additionally compares a regenerated record to the archived one.

## Where do errors go after adding sites?

The paired photographs and original receipts have a reference answer for each image. The additional files in `data/rivals` retain the categorical grades for both orientations. T means a match with the requested answer, R a match with the complementary answer, U neither. The references are distinct on these pairs. The data use the same 16-value order as the expansion records. Page questions lack paired references and do not enter this analysis.

Hold the selected image at either 84 or 336 sites and grow the other from 12 to 48. Let loss be the target match frequency before minus after. Let r and u measure increases in R and U respectively. Then loss = r + u. A positive r minus u together with positive loss means the increase in R accounts for over half of the net loss. The `reduction` cell subtracts the 7 to 1 value from the equal-weight value. The output includes transition counts with the before grades in rows and after grades in columns, in T, R, U order. A net increase in R is distinct from a direct transition from T to R.

```sh
python -m analysis.rivals
python -m analysis.rivals --full
python -m analysis.rivals --exact --full
python -m analysis.rival_precision
```

All 96 contrasts in each grading family resample complete photo or receipt pairs. Reader sizes share the same draws within a domain. This secondary check was designed after observing the 3B photo grade changes and before decomposing them. The directional test is on photographs at 336 selected sites. It requires positive lower bounds for the loss with equal coefficients, r minus u under that setting, and the reductions in both the loss and r under 7 to 1 coefficients. The other conditions extend the comparison. The joint criterion requires all four signs on both readers. These are simultaneous bounds for the listed contrasts. Their coverage does not extend to the search that suggested the comparisons.

The `flags` limits let every answer with a tie through stopping or truncation take any single category. The `flags_misses` limits also permit any locations for up to the observed number of selection errors while keeping the same decision across a request's cells. Each contrast has its own worst case. These sample bounds use the annotated source. The ordinary scores retain the preview errors. Neither a positive net contribution nor a direct transition localizes the image regions used to answer.

After recreating the four corresponding expansion runs and their inputs, recompute the classes with the following command.

```sh
python -m rerun.rivals sdheval3 sdceval3 sdheval7 sdceval7
```
