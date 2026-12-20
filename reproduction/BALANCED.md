# Distributing one preview's budget across repeated requests

This study compares spending the same extra 384 visual positions on a single page decision and on wider balanced reads. It also tests two upper bounds under a finite menu of balanced widths. The [earlier study](ONE_PREVIEW.md) documents the previous execution paths. The [arrival study](ARRIVALS.md) extends the question to multiple page counts and to pairings of a fixed set of requests.

## Data and inference

One gallery contains the same two pages in the same order. One input is a gallery and one exact question byte string. The [original protocol](QUESTION_MATCHING.md) supplies 184 galleries with 834 records and 831 inputs, grouped into 173 transitive components. An input with multiple records has one physical emission per action. Grade it separately for each record, then average the grades. Exact agreement is averaged after checking each record. The main comparison uses 813 distinct inputs from 166 galleries of size at least two. For component g, give a gallery of size n mass n divided by the total distinct inputs of g. Average the component totals and condition on eligibility. The 18 singleton galleries contribute to the full-input results only.

For each input, each reader answers once at every distinct action in a fresh, single-request prefill. Encoder features may be reused. Both orientations of both menus are measured directly, regardless of the predicted page. The `ratio` menu allocates 336 positions to the preferred page and 48 to the other. The `one` menu allocates all 384 to the preferred page. Keep original coordinates and nonvisual tokens. Three readers, two menus and the same 3B selector allow six comparisons per control. The reader index `3` denotes Qwen2.5-VL-3B, `7` denotes Qwen2.5-VL-7B, and `s` denotes SmolVLM2. The selector ranks pages by the long likelihood from 192 positions per page, or by its short counterpart from 96 positions per page. The reader receives the actual question. No annotated page enters the selection.

Each balanced read has 192+j positions per page. The allowed increments per page are the union of {0,48,96,192} and the one or two integer increments needed to divide 192 among n requests as evenly as possible. Each reader produces 7,671 answers. All actions preserve attention multipliers of one. These fresh reads allow the historical 576-position sensitivity to be replaced by the same inference path as all other balanced widths.

## Fixed policies

Integrate over every ordering of the distinct inputs in a gallery. All of the following spend exactly 384(n+1) visual appearances on n eligible inputs. Each new prefill is charged. Selector text, number of page sequences, reader text and generated lengths have separate ledgers. A visual charge alone cannot predict speed.

| Name | Allocation |
|---|---|
| Share | Preview the first question once and favor its chosen page for every request. |
| Discard | Use Share's first answer and balanced 384 on each remaining request. |
| Widen | Use balanced 768 once, balanced 384 on the rest. |
| Extra | Use balanced 576 twice, balanced 384 on the rest. |
| Two short | The first two questions each receive their own short preview. For all later questions use one of those two choices selected by fair coin. |
| Spread | If 192 = qn+r with 0 ≤ r < n, set j=q+1 on the first r questions and j=q on the rest. |

Base always uses balanced 384, spending 384n. Wide always uses balanced 768. Fresh applies one long preview and the associated 384-position answer to every question. Both Wide and Fresh spend 768n. See [the exact probabilities](analysis/balanced_policy.py) for the expectations over order.

## Hindsight comparisons

Let y(i,j) be the measured grade on question i at balanced increment j, averaged within repeated inputs. P chooses a list of n increments using these grades but commits the list before permuting requests. The expected contribution of an increment is therefore the mean of y(i,j) across i. F may assign increments directly to individual questions. Both programs use total per-page increment at most 192. Both also report the best grade when the sum must be 192. Their upper bounds apply only to the actual balanced width menu. They use answer grades and are unavailable to a selector.

The [dynamic program](analysis/balanced_program.py) retains the largest accumulated objective for each reachable exact expenditure after each request. It adds one allowed increment at a time. Lift every binary64 input grade to the same power-of-two denominator. Compare integer sums using the same count normalization throughout each program. Resolve equal values by smaller total expenditure and then the lexicographically smallest increment sequence. Submenus with and without the 48-position anchor measure sensitivity to the choice of widths. For P and F, the favorable and adverse bounds reoptimize the schedules at the corresponding grade endpoints.

## Reading the results

~~~sh
python -m unittest discover -s tests -p 'test_balanced*.py'
python -m analysis.balanced_expansion --out expansion.json
~~~

The full analysis reads the three compressed files `data/bpeval{3,7,s}.json.gz` and their previously aligned inputs. Store output in a new path. In each of the four grade panels, `eligible` and `full` are levels. The `scores` table contains Share minus each of ten controls on each reader and menu, plus six differences between the fresh Share-minus-Widen contrast and the original one. A single family of 66 columns uses 10,000 common resamples of 173 components with seed 261278 and a recomputed eligible denominator. It uses the centered maximum absolute standardized bootstrap deviation, with separate calibration by grade. Constant columns have no interval decision. All grades in the archive are fractions. Multiply a difference by 100 to report points.

The primary outcome follows the [MP-DocVQA evaluator](https://github.com/rubenpt91/MP-DocVQA-Framework/blob/master/metrics.py). It accepts similarity exactly 0.5. Report exact agreement, and a separate treatment scoring the literal reserved prediction `none`. The sample bounds allow arbitrary grades for a first-step top-logit tie or genuine cap, then a tie at any step or genuine cap. A stop on token 32 clears the cap flag. Use one shared unknown per physical call. The analysis also records changes from earlier paths in decoded text, margins, stop and tie flags and four grades. If the older call stored generated IDs, compare those as well. No assumption of identical arithmetic across paths enters the main score.

## Rebuilding the grades

For new inference use the [GPU guide](RERUN.md), all three checkpoints, the original pages, [aligned previews](PREVIEW.md) including the payload and execution checks, and [same-page records](QUESTION_MATCHING.md) in the same private working directory. The job commands below print the execution plan. Append `--run` to the job commands to execute with verified inputs. Review the development records before the full jobs. Development covers all 22 distinct balanced increments and four orientations, including reversed execution order. The raw grader also checks the previous fresh, split, rate and [mixed-ranking](DOCUMENT_MIX.md) calls against their original masks.

~~~sh
python -m rerun.jobs bpsm3 bpsm7 bpsms
python -m rerun.balanced bpsm3 bpsm7 bpsms
python -m rerun.jobs bpeval3 bpeval7 bpevals
python -m rerun.balanced bpeval3 bpeval7 bpevals
python -m analysis.balanced_expansion --data work/graded --out reconstructed-expansion.json
~~~

The three graded files carry the anonymous input order and score columns. Mismatches in pre-existing outputs halt reconstruction. Keep indexed records and model predictions local.
