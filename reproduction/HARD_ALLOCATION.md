# Is a nonzero partner allocation still useful?

The controls here test whether the final eighth of the retained budget should stay on the partner image. Both images go through the vision encoder. In Hard the partner has an empty visual span in the language model. Its delimiters, the ordered prompt, text keys and original grid positions remain. This measures a two-image prompt under sparse allocation. It does not measure the cost of removing an encoder call.

## Identify the interventions

Read the three numeric columns in eighths of the reader budget. The partner is the image the preview does not favor, in either display order. It gets the complement in each column. The two preview scores alone select the direction. The batch covers both directions and repeats the common B reading. Annotations enter construction and scoring. Neither answer keys nor reference page labels enter routing or generation.

| Rule | Sites on the favored image | Nominal prefix sum | Nominal suffix sum | Suffix multipliers per key, favored and partner |
|---|---:|---:|---:|---|
| B or 000 | 4 | 4 | 4 | 1 and 1 |
| 001 | 4 | 4 | 7 | 7/4 and 1/4 |
| Keep | 4 | 4 | 8 | 2 and 0 |
| Hard | 8 | 8 | 8 | 1 and no partner key |
| 101 | 7 | 4 | 7 | 1 and 1 |
| X | 7 | 4 | 8 | 8/7 and 0 |
| O or 111 | 7 | 7 | 7 | 1 and 1 |
| Z | 7 | 7 | 8 | 8/7 and 0 |

Nominal sums refer to the coefficients multiplying exponentiated logits before normalization. For a nonempty image the logit offset is the logarithm of the sum divided by the final number of sites. A zero sum on retained positions gives a negative infinite offset. An empty image has no division or logarithm. Text and delimiters retain coefficient one. Causality still applies.

In X, Z and Keep the partner can affect states formed in the prefix. X versus 101 changes the coefficients of both images in the suffix. At the first suffix query in the first layer the odds for any predicted visual key against a visible text key are multiplied by 8/7 in exact arithmetic. The [study of separate weights](SPLIT_WEIGHTS.md) tests (1, 0) and (8/7, 1) on the sites and prefix of 101 in its own batch. Hard uses a different set of sites. Nominal equality does not require equality of actual attention.

After undoing any batch swap, the two zero-based column lists in table order are 4,14,7,16,15,6,8,5 for the first image and 4,12,1,10,11,2,0,3 for the second. Repeated anchors (0,9), (4,13), (8,17) check consistency. Duplicate anchors share a grade in sensitivity calculations. Repeats never supply extra votes.

## Recompute scores and uncertainty

Run from the reproduction directory. The [replacement audit](REPLACEMENTS.md) prints a compact table. Detailed outputs include the complete families. The statistical analysis for pages uses NumPy as in [the environment instructions](RERUN.md).

~~~sh
python -BS audit_replacements.py --photos hard
python -BS audit_replacements.py --pages 7B
python -BS audit_replacements.py --pages Smol
python -BS -m analysis.hard_photo
python -BS -m analysis.hard_photo --compare-previous
python -B -m analysis.hard_page
~~~

**Photographs.** A 7B preview reads 48 sites per photo and a 7B reader keeps 288 of 768 sites. The full measurement covers 693 pairs and 4,220 requests in one fixed layout per display. Exclude the 136 calibration pairs from the five tests. The remaining 3,132 requests each have one vote. Compare X minus Hard and Z minus Hard on total successes and retained gains. Add Hard minus O on total successes only. Retaining more of O's corrections than O is impossible.

Resample 157, 226 and 174 pairs independently with replacement within their respective panels. Include all zero contributions. For each contrast the smallest integer radius covers at least 99/100 of the exact empirical mass. The union bound gives at least 95% for all five intervals together under that law. Independently vary each active tie or cap and recompute gain eligibility for each assignment. The same grade is used everywhere the call appears. Require a strict common direction in both checks. No equality follows from an unresolved difference.

**Documents.** The original 3B likelihood preview chooses a page without access to page labels or answer keys. Keep all 126 mistakes. Each reader uses 384 positions. One call per ordered display and identical question gives 831 inputs, expanded to 834 grade records. For each reader, average over records within each of 173 connected components, then equally across components. The first column of each oriented response is B. For grade a, credit retained is the positive part of min(a,O) − B. Compute it before averaging. H in these new analysis tables denotes Hard. In earlier [native page records](PAGE_ONSET.md) E denotes Hard and H denotes Keep.

For overall ANLS compare X with Hard, Z with Hard, Hard with O, X with 101, X with Keep, Z with O and X with Z. Include the same contrasts on retained credit except those involving O. Each of the two differences against O on its own gains is a nonpositive forfeiture difference and has no ranking test. There are 24 tests across both readers. The same component draws feed every contrast. Use 100,000 draws from PCG64 seed 26122017, sample bootstrap standard deviations and the 95,001st ordered maximum absolute centered standardized deviation. Constant contrasts have no direction decision. Regrading uses 0, 1 and unmarked local grade knots. Separate assignments across repeated references can widen the ranges. Exact-match results and the comparison dropping all six records with repeated inputs are descriptive.

**Scope.** All comparisons use new linked rows. Prior results for these questions were known. The two families are separate. Their coverage does not include a new population of questions, the selection process or a joint guarantee over resampling and adversarial regrading.

## Recreate the photo readings

Follow [the model and data setup](RERUN.md). Work offline after the public assets are installed. The generic runner schedules prerequisites. It neither rents equipment nor enforces the study's external time limits. The original run used one GPU, with 600 and 7,200 seconds as the respective worker ceilings. First use the ungraded pair, including a longer prompt. Check all split replays, reversed layouts and CPU token confirmations. Whole-prompt differences are recorded separately.

~~~sh
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs hfeval7
python -m rerun.jobs hfsm7 --run
python -m rerun.check_hard_photo_tokens --work work hfsm7
python -m rerun.hard_photo hfsm7 --work work
~~~

For the full comparison use one layout per pair and preserve the file of the new grades. The comparison path below is a new location. To require agreement with the supplied numerical export, use `--require-identical` on the grading command too.

~~~sh
python -m rerun.jobs hfeval7 --run
python -m rerun.check_hard_photo_tokens --work work hfeval7
python -m rerun.hard_photo hfeval7 --work work --save work/comparison/hard_photo/hfeval7.json.gz
python -BS -m analysis.hard_photo --data work/comparison
~~~

For raw comparisons use previous scored work folders for the [matched run](MATCHED_S.md) and the original direct 7B photo run, here both under `prior`. The first program checks all 16 common physical rows. The second is limited to the Familiar calibration pairs and the direct answers recorded there. It uses the earlier archived ordinary export by default. Supply `--ordinary` for a different linked export.

~~~sh
python -m rerun.hard_photo_link work prior
python -m rerun.earlier_photo_link work --prior prior --hard work/comparison/hard_photo/hfeval7.json.gz
~~~

## Recreate the paired page readings

Use the earlier [two-page input checks](NEUTRAL_PAGE.md) and [model setup](RERUN.md). The following schedule uses distinct job names for the two readers. Raw native inputs and the 3B preview are prerequisites. The tokenizer commands use the original offline assets with the GPU hidden.

~~~sh
python -m rerun.jobs hpsms hpsm7 hpevals hpeval7
python -m rerun.inputs verify pages 3b 7b smol2
python -m rerun.inputs index pages
python -m rerun.page_provenance
python -m rerun.jobs mppsm3 hpsms --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_hard_tokens.py hpsms)
python -m rerun.hard_page_check hpsms --work work
python -m rerun.jobs hpsm7 --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_hard_tokens.py hpsm7)
python -m rerun.hard_page_check hpsm7 --work work
~~~

The original study required both calibrations before both full evaluations. Each calibration used one excluded display and two prompts, repeated split checks and a separate 32-step stress call. Check the cosine against the whole prompt above 0.99 and record first-choice differences. Budget checks covered memory, disk, projection using the cost of 184 preparations and 831 stress calls, and a 12,000-second combined worker allowance. The separate 2,400-second validation allowance covered dispatch checks, transfers, reconstruction and token verification.

~~~sh
python -m rerun.jobs mppeval3 mppevals mppeval7 --run
python -m rerun.jobs hpevals --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_hard_tokens.py hpevals)
python -m rerun.hard_page_check hpevals --work work --save work/comparison/hard_page/hpevals.json.gz
python -m rerun.jobs hpeval7 --run
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_hard_tokens.py hpeval7)
python -m rerun.hard_page_check hpeval7 --work work --save work/comparison/hard_page/hpeval7.json.gz
mkdir -p work/comparison/grids
cp data/preview.json.gz work/comparison/
cp data/grids/mppevals.json.gz data/grids/mppeval7.json.gz work/comparison/grids/
python -m analysis.hard_page --data work/comparison
~~~

The archived preview and grid identify and orient the original requests. The raw checks require the new decisions and identities to agree. No historical grade replaces an answer in a new run. When previous neutral and native work folders are available, compare the shared physical protocols separately. Add `--require-identical` to compare drift counts with the supplied reports. Missing token histories in earlier records cannot certify token agreement.

~~~sh
python -m rerun.hard_page_link --work work --prior prior
python -m rerun.hard_native_link --work work
~~~
