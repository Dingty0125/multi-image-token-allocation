# Five linked readings for a fixed visual budget

Start with the four photo panels. The following command uses only Python 3.11 or 3.12, with no model, network or additional packages.

```sh
python -BS compare_five.py --photos
```

The output shows the same 4,220 requests throughout. Read a bit from left to right as the predicted image's share of the retained **sites**, the **prefix sums** of assigned coefficients, and the **suffix sums**. Zero denotes an even split. One denotes a 7 to 1 preference. The prefix includes image delimiters. The suffix runs from the first user-text token through generation. B = 000, M at Q = 001, C at P = 100, the allocator with a balanced prefix = 101, and the ordinary allocator O = 111.

| Bits | Correct | Of 522 corrections |
|---|---:|---:|
| 000 | 2,596 | 0 |
| 001 | 3,078 | 361 |
| 100 | 2,856 | 409 |
| 101 | 3,200 | 477 |
| 111 | 2,937 | 522 |

**Change how one candidate answers.** Hold the reference at 111. With uneven counts, equal nominal suffix sums require unequal coefficients per key. Restoring unit coefficients turns 100 into 101, retaining the same sites and prefix. Against 001 the overall ranking changes. The same 001 answers lead 100 by 222 and trail 101 by 122. They trail both on corrections.

**Change which answers qualify.** Hold 001 and 100 fixed. A correction occurs where 000 fails and the reference passes. When the reference changes from 111 to 101, the 477 shared corrections give a net of −36 for 001. Another 45 leave, carrying a net of −12. The 289 entering corrections carry +172. Thus −48 on 522 becomes +136 on 766. These are retrospective, request-weighted counts on the four constructed panels. The [complete comparison](EIGHT_CHOICES.md) gives the paired checks and alternative values for corrections.

## Use a new file

```sh
python -BS compare_five.py --photos --export > five.csv
python -BS compare_five.py --csv five.csv --weight rows
```

One CSV file represents a single budget, grade rule and ordered set of requests. Use the header `group,request,000,001,100,101,111`. Give one row per reference record. Use the same input, rankings, prediction, prompt, order and physical positions wherever the treatment allows. Within each group the request keys must be unique. Supply five grades from zero to one as integers, decimals or fractions. Keep failed requests. With `--weight rows` each row has unit weight. With `--weight groups` the output is in points, averaged within groups then equally over groups. Keep extra call and flag records for sensitivity checks. The CSV alone cannot check execution matches or produce the uncertainty analysis.

For baseline grade b, reference o and candidate x, retained credit is max(0, min(x, o) − b). In the changed-reference breakdown, split the two threshold intervals into intersection and the two differences before summing. The tool reports exact fractions for the supplied row grades. All five readings are necessary to display the entire table. See [how to request fewer grades](ANCHOR_SCREEN.md) when only a particular signed difference is needed.

## Apply the two suffix rules to original two-page questions

Run these examples locally in the reproduction directory. Only the full analysis and verification tests require NumPy.

```sh
python -BS compare_five.py --pages 7B --ratio 7
python -BS compare_five.py --pages Smol --ratio 3 --exact
python -m unittest discover -s tests -p 'test_neutral_page*.py'
python -m analysis.neutral_page
```

The first two commands use the study's fixed 111 reference and equal component weights. The last returns both grade families with all four reader and quota settings. Study ANLS uses the best normalized edit similarity over references, counting similarity of at least one half. Exact agreement is secondary. Lowercase and strip exterior whitespace. Empty predictions and the reserved answer `none` receive zero. Both metrics are in points on all records, including records with no positive gain.

The [earlier document study](PAGE_ONSET.md) defines the subset, both reading configurations and the origins of the 3B preview. All 834 original question records, including the 126 preview misses, remain. Among the 831 distinct questions on ordered pages there are three repeated inputs with two reference records each. Grade each against its own labels before averaging within components. The secondary exclusion removes all six records and recomputes the weights. These are new readings of previously studied questions.

The files in `data/neutral_page/` are compressed grade exports for 7B (`npeval7`) and SmolVLM2 (`npevals`) plus a JSON summary of matched historical rows. The exports align with the earlier grids by group, display and iteration. The input key links repeated requests. Preview direction is recomputed from the two mean question log likelihoods in `data/preview.json.gz` with first page winning a tie. Answer labels and annotated page indices do not determine the allocation. Both directions were generated.

| Predicted page | Ratio | B | M | C | 101 | O |
|---|---:|---:|---:|---:|---:|---:|
| First | 7 to 1 | 4 | 5 | 7 | 6 | 8 |
| Second | 7 to 1 | 4 | 3 | 1 | 2 | 0 |
| First | 3 to 1 | 13 | 14 | 16 | 15 | 17 |
| Second | 3 to 1 | 13 | 12 | 10 | 11 | 9 |

Indices start at zero. The first block allocates 336 and 48 sites when skewed. The second uses 288 and 96. Each has 384 sites and one balanced 192/192 anchor. Multiply the predicted page's visual terms by the assigned sum divided by its site count, and likewise for the other page. Keep the final site count in the denominator when only some keys are visible. Keep the scores of nonvisual keys unchanged before normalization. At 3 to 1, C uses multipliers (2/3, 2), while 101 uses these only during the prefix. The two balanced copies agree in active tokens, gaps, answers and first-logit fingerprints by construction checks. Other comparisons between the blocks can include batch effects.

The `score` and `exact` keys index the two grade outcomes. For each reader and quota `all` holds five means and `kept` holds correction credit. R in machine output refers to 101. The ordinary gain is `kept.O`. The four overall differences are RO, MC, MR, RC, read as left minus right. A K prefix denotes the three differences in retained amounts. For each grade the 28 simultaneous intervals use the same 100,000 draws of all 173 components, PCG64 seed 261492 in component order. The 95,001st maximum in ascending order is the higher 95th percentile. The scale is the sample standard deviation over draws. A constant column contributes no maximum, interval or direction.

Allow every active top tie and every exhaustion of 32 decisions to take any admissible grade. A stop on decision 32 still counts as a stop. Within a record, recompute anchor eligibility as the grades vary. Enumerate zero and one, adding fixed grade knots for ANLS. A common ordering makes credit linear between knots. Varying repeated references independently gives outer bounds. A signed conclusion requires both the simultaneous interval and the separate regrading range to clear zero in that direction. The two procedures give no joint confidence guarantee. Treat opposite MC and MR signs as a reversal only if both meet the rule in the same setting. No interval adjusts for prior observations or for the choice of this question.

The numerical implementation reconstructs bounded edit fractions. It forms component means and compares squared standardized maxima exactly. With integer-scaled centered bootstrap sums t and D resamples, each squared standardized deviation equals D(D−1)t² divided by D sum(t²) − sum(t)². The code ranks those ratios jointly and computes signs independently of formatting. Results retain both exact sensitivity endpoints as strings. The fallback beyond Python's decimal conversion limit uses two hexadecimal integers separated by a slash.

## Recreate the readings from model assets

Follow [the model setup](RERUN.md) for the environment, public data terms, model revisions and file locations. Use the reader and processor versions listed there. From the reproduction directory, the first command prints the schedule. The next commands check the caches, index the pages and run the excluded development records. Use one device at a time.

```sh
python -m rerun.jobs mppsm3 npsms npsm7 mppeval3 mppevals mppeval7 npevals npeval7
python -m rerun.inputs verify pages 3b 7b smol2
python -m rerun.inputs index pages
python -m rerun.page_provenance
python -m rerun.jobs mppsm3 npsms --run
python -m rerun.neutral_page_check npsms --work work
python -m rerun.jobs npsm7 --run
python -m rerun.neutral_page_check npsm7 --work work
```

On the ungraded display each reader checks all 18 active rows on the original question and a longer prompt, with repeated split execution, a fresh cache and reversed order. The 32-step forced stress run is separate. The cosine requirement above 0.99 compares first logits against a single forward pass. The stronger diagnostic adds first-choice agreement and a floor above 0.999. Formal runs use a single order. Passing the development checks does not establish invariance to other execution layouts.

The original study used [the earlier resource rule](PAGE_ONSET.md#reconstruct-the-18-readings-with-model-weights) on one RTX 3090. Both development jobs, projections and archive checks preceded the decision to evaluate both readers. The runner reconstructs the model jobs and checks both development results before evaluation. It does not enforce private time budgets or manage rented devices.

```sh
python -m rerun.jobs mppeval3 mppevals mppeval7 --run
python -m rerun.jobs npevals --run
python -m rerun.neutral_page_check npevals --work work --save work/npevals.json.gz
python -m rerun.jobs npeval7 --run
python -m rerun.neutral_page_check npeval7 --work work --save work/npeval7.json.gz
mkdir -p work/comparison/grids work/comparison/neutral_page
cp data/preview.json.gz work/comparison/
cp data/grids/mppevals.json.gz data/grids/mppeval7.json.gz work/comparison/grids/
cp work/npevals.json.gz work/npeval7.json.gz work/comparison/neutral_page/
python -m analysis.neutral_page --data work/comparison
```

Use `--require-identical` in the evaluation checks to compare the entire reconstructed exports with the recorded ones. The earlier input grids supply the metadata and alignment checks. A different environment can cause historical or new readings to differ. To independently verify that generated text decodes from each saved trajectory, run the offline processor from within the work directory. Substitute any of the other three run names for `npevals`.

```sh
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B ../rerun/check_neutral_tokens.py npevals)
```

For historical differences only, generate the earlier `poevals` and `poeval7` records using the [previous commands](PAGE_ONSET.md#reconstruct-the-18-readings-with-model-weights). With both layouts in the same work directory run

```sh
python -m rerun.neutral_page_link --work work --require-identical
```

Use `--prior PATH` to point to a separate directory for the earlier layout. Seven of the first nine new rows have matches. The map from new to old is 0→0, 1→1, 3→12, 4→4, 5→14, 7→7, 8→8. These rows include M at Q and C at P in both directions. No older row represents 101. The comparison checks the three available anchor fingerprints and tracks differences in active tokens, answer strings, gaps, stopping and grades. The selected comparison uses each input's four eligible rows. The three repeated inputs count once per generation and twice per reference grade. Response comparisons require the raw work directories. They cannot be recovered from grade exports alone.
