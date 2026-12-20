# Comparing the strength of two interventions

Hold the visual cache fixed. One can favor the predicted image by lowering the other image's weight or by raising the prediction's weight. An equal change to the odds between images leaves a difference in how much the images compete with text. A second comparison matches an attention change in expectation. This experiment follows the [two separate interventions](ORDINARY_SUFFIX.md) on the same data.

## Recompute the results

Run in the directory containing this guide with Python and NumPy as in the [environment guide](RERUN.md). Use a fresh name for the output file. The analysis uses only the exported numerical records. The separate checks reconstruct all 1,920,000 centered values, both endpoints for each regrading range, bracket counts, endpoints and residual errors.

~~~sh
python -B -m analysis.matched_dose data > dose-results.json
python -B -m analysis.matched_dose_independent data/matched_dose/dseval7.json.gz dose-results.json
python -B -m analysis.matched_dose_knots data/matched_dose/dseval7.json.gz dose-results.json
python -B -m analysis.matched_dose_signs data dose-results.json
python -B -m analysis.matched_dose_first data
python -B -m analysis.matched_dose_verify data
python -B -m unittest discover -s tests -p 'test_matched_dose*.py'
~~~

The preview and reader share the same frozen 7B model. Preview each image at 48 sites. Choose the higher Yes minus No logit for presence or the lower one for absence, breaking ties in favor of the first display slot. The selected image gets 252 sites, the other 36. Hard alone rebuilds the prefix with all 288 sites on the selected image. Retain wrong predictions. No answer or evidence annotation enters this decision.

| Order in analysis | Predicted multiplier | Partner multiplier | First slot selected | Second slot selected |
|---|---:|---:|---:|---:|
| O | 1 | 1 | 8 | 0 |
| Hard | 1 | no sites | 16 | 10 |
| D | 1 | 0 | 14 | 12 |
| U | 8/7 | 1 | 7 | 1 |
| S4 | 1 | 1/4 | 5 | 3 |
| U4 | 4 | 1 | 6 | 2 |
| S36 | 1 | 1/36 | 13 | 4 |
| U36 | 36 | 1 | 15 | 11 |

Use zero-based physical columns after reversing the batch permutation. Columns 17 and 9 repeat O at 8 and 0. Every multiplier acts from question prefill through generation. All other keys and all prefix operations have coefficient one. With fixed logits the S and U choices at a common factor r give the same conditional distribution within the visual keys. U gives r times the combined unnormalized visual weight of S. Later logits can differ.

## Match the initial change

For the first decoder layer, let p and q be the original attention probabilities on the selected and partner images at one head and suffix prefill query. Let t cover all remaining keys. The total variation after boosting by r is (r−1)p(q+t)/(1+(r−1)p). After dividing the partner weight by r it is (r−1)q(p+t)/(r−(r−1)q). D changes the probabilities by q in total variation. Average across heads and prefill queries within a request. Do not include generated queries. Raw records include both orientations' grouped log sums. The numerical export retains their hash, shape information, error maxima and positions, and each orientation's six shifts in units of 10⁻¹². The six entries begin with D and follow the table.

An initial ungraded development attempt rejected FP32 group log sums at the original absolute tolerance. Its first prefill exceeded 0.0001. No row had finished. The corrected diagnostic uses 32-key tiles of FP32 products and FP64 accumulation, scaling and log sums. A separate FP64 matrix product checks the same states. Require log error below 0.0001, group mass and TV errors below 0.00005, including comparison with the actual per-key biases. Keep the earlier FP32 errors as a diagnostic. Even a nonzero mass can round to zero. Remove masked groups before normalizing the remaining logs.

The first-query readout uses the first prompt token on the selected orientation. Its compact file contains 28 triples of little-endian FP64 log sums per request. At each head, the boost reaches D's TV exactly when (r−1)pt equals q. The headwise sign uses log masses to handle underflow. Request summaries report differences after averaging. Full-prompt scores and all statistical tests use the whole prefill. This separate description cannot alter the assignment.

Choose the smaller of D and U36 as the target for that request. Randomize between O and D, then separately interpolate consecutive choices along O, U, U4, U36. At an endpoint use the first exact match. At zero choose O for both. Round the upper probability to multiples of 1/16,777,216 with ties to even. A draw selects one complete reading. Use the exact conditional expected grade with those probabilities. Equal expected TV permits different distributions across heads, questions and layers. It imposes no equality on later states. The recorded measurement is a softmax diagnostic, with no claim of runtime acceleration.

## Reading the numbers

The scoring unit for totals is 1/16,777,216 of a hit, even for a deterministic choice. In a panel divide each total by `unit` to recover expected hits. Divide the integer TV totals by `tv_unit` and the corresponding number of requests. Divide `quartiles_x4` by four times `tv_unit` to obtain linearly interpolated quartiles. Divide each choice count by `weight_den` to obtain a mean choice probability. Weighted TV sums require both `weight_den` and `tv_unit`. Divide `max_abs_errors` by `unit` and `tv_unit`. These three errors correspond to D* versus target, U* versus target and D* versus U*. Ratios are numerator and denominator pairs. Missing ratios have a zero denominator.

Keep Familiar as calibration only. Evaluation uses all 3,132 requests on Single, Two cues and the U panel. E marks O errors corrected by Hard in this batch. The 16 paired tests compare D* with U*, S4 with U4, S36 with U36, D with U4 and D with U36 on all requests and on E. On E alone, each of D*, U*, S4, U4, S36 and U36 gets a majority test of twice expected corrections minus the size of E. The main contrast is D* minus U* on E. Positive and negative parts refer to differences in conditional expected scores per request. They assume no joint random draw across policies.

Draw complete pairs with replacement within the three evaluation panels in order, retaining zero contributions. Use 157, 226 and 174 pairs, one PCG64 stream seeded with 26122061, 120,000 draws in blocks of 1,000 and one common matrix per panel per block. The radius is the 119,626th ordered absolute centered deviation per contrast. Check the two ranks 40 positions away and the counts strictly below and at or below that radius. Separately, free each tied or capped grade, use the same value wherever it appears and recalculate E. Optimize one contrast at a time. Require both ranges strictly on the same side of zero for a direction. These exploratory checks are conditional on the reused panels and protocol. The resampling estimates have simulation error.

The last numerical check uses 160 decimal digits to verify the direction of all 354,480 descriptive head comparisons at the first suffix query. It stops if an unresolved comparison appears. The inputs are the archived log sums. This check has no role in the fixed family of 16 tests.

## Recreate the measurement

Follow the [input instructions](RERUN.md) in a fresh work directory. Use the offline assets and one idle GPU. Model recreation checks the original GPU name and software versions. The numerical analysis runs on CPU. Allow at least 6 GiB free disk after configuring the inputs. Run the small CPU fixture and one ungraded pair before the full pass.

~~~sh
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs dseval7
python -m rerun.matched_dose_fixture --work work
python -m rerun.jobs dsdev7 --run
python -m rerun.check_matched_dose_tokens --work work dsdev7
python -m rerun.matched_dose dsdev7 --work work
~~~

Check the two row orders, uninstrumented split replays, 180 whole-prompt comparisons, minimum cosine above 0.99 and changes of the first token. The reader must reserve less than 90% and retain over 10% observed free memory. Require the reported projection at most 6,800 seconds. The initial rejected attempt used 16 seconds rounded up. The remaining limits were 584 and 7,200 seconds, including setup. The launcher sets the timeouts two seconds inside those limits. The fixture log, matching process and clock records and the independent token check are required. Output blocks alone do not authorize grading. Preserve failures. Run one primary pass only.

~~~sh
python -m rerun.jobs dseval7 --run
python -m rerun.check_matched_dose_tokens --work work dseval7
python -m rerun.matched_dose dseval7 --work work --save work/comparison/matched_dose/dseval7.json.gz
python -m rerun.matched_dose_extract work work/comparison
python -B -m analysis.matched_dose work/comparison > local-dose-results.json
python -B -m analysis.matched_dose_first work/comparison
~~~

Add `--require-identical` to the export command for exact agreement with the packaged numerical records, including the measurement digests. For the earlier run in a folder named `prior`, run `python -m rerun.matched_dose_link work prior`. Compare with [the recorded checks](data/matched_dose/links.json). The earlier study shares ten physical columns including both O duplicates and four selected actions per request. The link checks the preview, prompt, roles, physical readings, trajectories, grading, flags and E membership. A disagreement prevents treating the two runs as the same measurements. Results in this study are recomputed from its own batch.
