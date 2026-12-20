# Reproducing the experiments

[Paper tables by number](../TABLES.md) · [Study overview](../README.md)

Section labels in these guides refer to the concise appendix. [The evidence ledger](../checks/main-claims.md) uses page numbers in the full appendix.

A selector predicts which image a question refers to. A reader can retain more locations from that image, increase the nominal weight of its existing visual keys or do both. Which change also gets the answer right on the requests that the joint intervention corrects?

[Browse results by experiment](RESULTS.md) for the settings, uncertainty estimates and sensitivity checks behind the paper.

## Read the first two tables

Run `python -BS cache_comparison.py` to rebuild **Table 1** and both examples in the introduction from the anonymous readings. It uses only the standard library. The Shared column counts the positive change that also occurs under Hard on the same request. Each photo request gets one vote. On pages the credit is first averaged within each connected component.

For the uncertainty checks, run `python -BS -m analysis.ordinary_suffix` for photos and `python -B -m analysis.decomposed_page` for pages. The latter needs NumPy. Each comparison holds the original cache fixed until Hard rebuilds it. Use [the strength comparison](MATCHED_DOSE.md) to check what changes when the image odds or the expected initial attention shift are matched on photos.

## Check the overlap for both changes together

Run `python -BS shared_improvement.py` to reproduce the three overlaps in Table 2 with only the standard library. The [three-policy guide](SHARED_IMPROVEMENT.md) also shows how to run this calculation on your own matched scores. Use `--panel 7B-exact` to give each document record one vote and require an exact answer.

The same numerator answers two questions. Of 389 errors that moving all sites to the predicted photo corrects, 328 are also corrected by matching the weight totals on the previous prefix. Of 356 errors corrected by matching weights, the same 328 are corrected by moving sites. On documents with partial credit, sum the shared increment on each question with identical weights before dividing. The output also gives the limits implied by pooled and per-group summaries. Use `--panel photos --cues supported` to restrict the calculation to the cues supported by two checks from the same model family.

## Separate the two changes on the same photo prefix

Does masking alone recover the same answers as the joint change? The [ordinary-prefix comparison](ORDINARY_SUFFIX.md) fixes all stored states at O. Run `python -BS -m analysis.ordinary_suffix` for the two paths to Z and `python -BS -m analysis.ordinary_patterns` for all joint outcomes. The 389 corrections by Hard over O are disjoint from the 391 corrections by O over the equal split. The [balanced-prefix split](SPLIT_WEIGHTS.md) starts at 101 and answers a separate question.

## Test more suffix weights on the same stored page keys

Use `python -B -m analysis.page_suffix` with NumPy. The [two-page study](PAGE_SUFFIX.md) compares eleven assignments and an answer-aware upper bound on the original 336/48 prefix. Its 12 tests have their own shared component draws. This is a different calculation from sweeping the question weights on two equally sized photo prefixes.

Can masking the partner alone recover the same document answers? Run `python -B -m analysis.decomposed_page` for [the separate mask and boost comparison](PAGE_DECOMPOSITION.md). The two extra choices change the total nominal visual weight. The output includes both signed changes, the fraction of Hard's new credit shared by each choice and the incremental credit from expanding the menu. The upper bounds can inspect the answers.

## Which corrections should a replacement keep?

Use `python -BS -m analysis.reference_choice` to select O's or X's corrections over the equal allocation. Run `python -BS -m analysis.reference_prices` to give those questions more than one point per correct answer. The [decision example](PROTECTION.md) distinguishes a restricted comparison from the full eight-policy menu and explains why the two stability checks differ.

## Reproduce the opening example

Run `python -BS start_here.py` to recover the counts and grading ranges in Figure 1, four comparisons on the calibration photos, both receipt examples, the point estimates on the two starting times, and the movement bounds for both document readers. See [the photo guide](PHOTO_MATCH.md) for simultaneous limits and [the summary guide](MOVEMENT.md) for a check with separate files. The command first reconstructs the photo choices in a process that receives only the preview logits.

### Audit a replacement

Run `python -BS audit_replacements.py --photos matched` for total credit, retained corrections, other repairs and losses. The [guide](REPLACEMENTS.md) covers restricted photo cues, document grades, exports and your own CSV. The [Hard comparison](HARD_ALLOCATION.md) assigns every site to the predicted image and includes both document readers.

Which previously fixed errors matter? Section E.1 keeps both candidates fixed. On 391 corrections by the ordinary allocation Keep preserves 58 fewer than 101. On 676 corrections by X it preserves ten more. This shift clears both checks. The ten-hit lead remains uncertain. Run `python -BS -m analysis.reference_choice` from this directory. In `cells`, the three entries are the number of B errors and successes of Keep and 101 on those errors. In `lines`, the two entries are total hits and hits on the ordinary allocator's corrections. Only the eight policies from the Hard photo run enter this separate retrospective calculation.

### Revisit the last eighth of the budget

[Keep the same prefix as the 7 to 1 allocator](SITE_CREDIT.md) and compare it with spending every site on the prediction. Run `python -B -m analysis.site_credit` for three panels. To check the photo majority using only the earlier pairwise summaries in the paper archive, run `python -BS -m analysis.site_margins ../figures/inputs/hard-photo.json`. The second command requires no individual records.

Run `python -B -m analysis.credit_scale` for the [same comparison across grading rules](CREDIT_SCALE.md). With exact match and equal votes per record, Z retains 6 of 48 Hard improvements on the 7B document questions. The output also lists common thresholds, group weighting, repeated-input exclusions and changes allowed on flagged responses.

Run `python -B -m analysis.preview_mix` to [match the prevalence of preview errors](PREVIEW_MIX.md) without changing any assignments. On records where the choice matches the annotation, Z retains 84.32% of Hard's improvement on photos and 7.35% on the original questions with the 7B reader.

For a separate comparison with balanced nominal prefix sums, use `python -BS audit_replacements.py --photos split`. The [two-multiplier study](SPLIT_WEIGHTS.md) tests masking and upweighting independently. Both change from 101 to X.

### Match nominal suffix sums before comparing site choices

Run `python -BS matched_sites.py` to [compare site allocations](MATCHED_S.md) under two schedules of fixed nominal suffix sums on the same evaluation questions. Add `--export` to inspect every paired grade and its flag or `--panel pool` to include calibration. The six balanced-prefix readings cover both count splits at three suffix settings. Two additional rows use the ordinary prefix.

### Try eleven suffix weights on the same prefix

Run `python -BS prefix_menu.py` to [compare weights](SUFFIX_MENU.md) with changing the retained locations. Separate the settings chosen using one set of photo pairs from the upper bound obtained by consulting every reference answer.

### Compare corrections on all errors of the equal split

Run `python -BS -m analysis.baseline_errors` to [rebuild the correction counts](BASELINE_ERRORS.md) in Table 7 and the [comparisons by error type](results/suffix.md#error-contrasts). Keep chooses one weight on Familiar. Any consults the evaluation answers. The comparison to 101 uses identical requests, including all routing errors. The sign check resamples complete photo pairs and recomputes eligibility under regrading.

### Check whether the clause picks a unique photo

[Repeat the visibility calculation](VISIBILITY.md) with `python -B -m analysis.visibility`. Compare the original readings with the subset on which two masked machine inspections agree with the designated cue assignment. The filter keeps both polarities and both orders together. Exact ranges show the effect of letting any of the excluded cues back in. All primary grades stay in the original files.

### Check whether the same error recurs

[Compare two definitions of a correction](TARGET_PAIRS.md) on the same intended photo. Run `python -BS paired_targets.py`. The joint task needs B to fail at least once. A repeated error needs B to fail twice. The comparison of M and C at Q on Two cues changes from −4 on repeated errors to +65 on the joint task. Both require two correct replies from O and from any successful control. The four-count deficit is uncertain under whole-pair resampling. `python -BS -m analysis.target_resampling` reproduces all 51 empirical distributions, including an exact check of the two control rankings under the joint task.

[Deleting the selection clause](ERASURE.md) asks whether the allocation can carry a choice. `python -B -m analysis.erasure` uses the original signed prediction and original gain set in each nine-row run. It also counts opposite target answers on the same display, sharing each physical reply across repeated lookups.

### Match the mask or the nominal image totals

At native total, keep the balanced (000) and joint (111) grades and link the two controls at each start on the same request. With bits for counts, prefix skew and suffix skew, the two pairs are 011 and 100 at P, 001 and 110 at Q. Pair 001 with 100 to compare single changes relative to 000 on corrections by 111. The experiments divide each nominal sum by the final count, including before all keys are visible. [An exact two-layer example](PARTIAL_SCHEDULE.md) shows why specifying just totals and start can leave the comparison open.

[Compare the same grades in two ways](PREFIX_PAIRING.md). A switch from C alone to M alone becomes a change from neither to both if the two C readings exchange places. The number of changed successes at the level of requests or grade thresholds, counted once per affected threshold, is invariant.

[Split the gains by agreement](AGREEMENT.md) using the same two files. In the Familiar example the 42 gains on which counts and suffix weighting alone differ contribute −14 to the early comparison and −3 to the late comparison. The remaining 89 gains contribute −45 and +43. The calculator also computes sharp limits given three different levels of retained information.

### Request only the necessary additional grades

[Plan extra grades](ANCHOR_SCREEN.md) after aligning the two files and checking both anchors. On Familiar, 115 of 1,088 reversed grades reproduce all four signed differences under the one-way condition. The same tool lists indispensable grades for the two profiles missing in those earlier batches and gives an offline example using fractional scores.

### Isolate counts, prefix weights and suffix weights

[Compare all eight readings](FACTOR.md) on 226 different photo pairs with identical base questions within each pair. Run `python -BS factor_choices.py` to check all 1,808 predicted directions. Use the two CSV exports to compare counts and suffix weights both in isolation and by removal. The full export adds prefix weights as a third competitor. Both previously missing profiles are measured on these pairs. The guide includes a direct check of the signed totals from a subset of the grades.

For those two eight-setting studies, `python -BS paired_readout.py` prints the counts, compares the layouts at each request and decomposes the observed changes. Add `--json` for exact integer totals. Use the full analysis for sampling limits and flag checks.

### Give the same preview choice to every reading

[Check the four wordings](HINT.md) on 174 other pairs. Run `python -BS hint_choices.py` to reproduce the 696 predicted directions in isolation. Export two eight-grade CSVs and use `prompt_change.py` to measure what changed on common gains and what came from different gains. The same tool integrates fractional scores on user-supplied grids.

[Score the same 84 corrections](HINT_TRANSFER.md) under each choice of word. From this directory in the analysis environment run `python -B -m analysis.hint_transfer`. This gives the complete comparison on all four original sets, the overlap of word and weighting successes and the empirical resampling check.

[Compare overall results and the original fixes](PHOTO_POOL.md) across the four 7B panels. From this directory run `python -B -m analysis.photo_pool`. The output includes the resampling law, replacement losses and grade limits.

[Score all eight settings](EIGHT_CHOICES.md) on the same four sets. Run `python -BS choose_reading.py --table --value 3` for a one-screen comparison when saving an original correction earns three units. Run `python -B -m analysis.eight_choices` to recompute both the six planned comparisons on Familiar and Single and the tradeoff among all eight on the four panels. The guide specifies which settings were added and which scores were already known.

### Check the receipt calculation

From this directory, use Python 3.11 or 3.12. The following command needs only the standard library and the included grades.

```sh
python receipt_example.py
```

For 7B at 384 sites, the weight change answers 143 more requests correctly overall but 20 fewer among the 183 corrections. The latter count comes from 47 gains recovered by weights alone and 67 by sites alone. It describes this sample. The paired sampling interval includes zero.

Now hold total weight fixed and compare 96 with 384 sites. Across 1,488 requests, the signed change is +294 units. Of these, +49 arise on requests corrected at both widths and +245 from entry and exit. Removing links between widths allows the first contribution to vary from −24 to +114. Adding one flag for each receipt pair narrows it to +7 through +81. The flag says whether any one request improved at both widths. It requires the B and O matches when collected. The program also reconstructs the 3B switches.

To try a reduced record, choose an empty working directory called `work` under this directory or pick new output paths. The first file contains anonymous paired grades. The second keeps only the group counts and flags. The last command works from the second file alone.

```sh
mkdir -p work
python receipt_example.py --rows 7 > work/receipt.csv
python release_bounds.py make work/receipt.csv F > work/flags.json
python release_bounds.py read work/flags.json
```

These are attainable limits for fixed grades. See [grouped records and matching](ALIGNMENT.md) for the required inputs, sharp endpoints and partial-credit counterexample. [A comparison of ranking rules](RANK_RECOVERY.md) shows why the signs can differ. [Entry and exit](GAIN_TURNOVER.md) explains the limits from counts alone. For an application to reusing a previous page choice see [the two-question comparison](CHANNELS.md).

The [opposite direction check](REVERSED_GAINS.md) asks whether a correction or switch still counts when an allocation toward the other image must fail. The [expanded comparison](REVERSED_MENUS.md) matches the same requests across two executions and checks other measured splits.

With partial credit, an input can improve at both widths over different intervals. The [question and threshold comparison](CREDIT_TURNOVER.md) shows how to compute both contributions. For a separate test across longer documents, see [the complete answer table](CENSUS.md) and [the best common page](COMMON_PAGE.md).

The [two-page reader comparison](FETCH.md) tests whether the reader can reuse the 192 visual features per page that already served a question-likelihood scan. It separates fixed rules from the best answer attainable by choosing among eighteen reuse settings with the references in hand. The [one-page limit](BATCH_WINNERS.md) addresses known question batches with shared feature storage.

The [integer grid](DENSE_OBSERVATIONS.md) checks all positive sums and site counts on the selected example. The [paired prefix study](HISTORIES.md) explains how to hold positions fixed while replacing extra features and how to compare cached states with the same visible keys. The [two-layer example](CACHE_EXAMPLE.md) shows how an image marker can preserve an effect of hidden sites.

To check what determined the selected image, run `python -BS verify_selection.py`. A separate copy of the selector receives only numeric scores. The [selection guide](SELECTION.md) explains the input order, the 6,091 reconstructed decisions and where annotations enter the study.

## When do key weights take effect?

Use the [weighting guide](ONSET.md) to compare two sets of controls on the same gains. The photo and [two-page document](PAGE_ONSET.md) examples use only the standard library. Its first line of counts starts from gains where neither control succeeds when key weighting starts early. Columns show the outcome when weighting starts at the question.

```sh
python onset_example.py
python onset_example.py --pages 7B
python photo_choices.py
python onset_example.py --photos familiar
python onset_example.py --photos single
python -m analysis.onset_order
python -m analysis.onset_exact
```

The two exact constructions test what constant visual inputs can produce. After installing the analysis dependencies, reproduce the historical results for both readers, both scores and the two image orders.

```sh
python -m rerun.onset_history
python -m analysis.onset_displays
python -m analysis.onset_votes
python -m analysis.onset_rules
python -m analysis.onset_competitors
```

The vote and rule analyses recompute gains using ten human answers on each target image. They compare a common rule with a separate rule per request. The last analysis asks which gains survive when the reversed allocation must also fail, keeping the images in their displayed order.

For the separate 3B receipt measurement run `python -m analysis.onset_results`, `python -m analysis.onset_changes` and `python -m analysis.onset_added`. See [the linked comparison](ONSET.md) for the matched grids, the 55 original switch IDs, the distinction between two correct answers and an eight-grade switch, and the two schedule-specific comparisons.

Run `python -BS role_mask.py --example` to identify which query masks agree with a recorded additive bias. Run `python -BS role_example.py` to count the recoveries on the four-mask photo study. [The query comparison](PREFIX_ROLES.md) also covers the two-reader construction, four CSV files from another model and the joint family of sixteen comparisons. With NumPy installed, run `python -m analysis.role_totals` for the separate retrospective check. For P and V it gives the M minus C difference on all questions, on B failures corrected by O, and on the remainder. These masks begin at the same query. Use each batch's own anchors.

The [paired photo comparison](PHOTO_MATCH.md) uses two starting positions in the same batch, with both layouts on each pair. Run `python -m analysis.photo_match` for the designated comparisons and `python -m analysis.movement` for bounds after removing the links. The [movement guide](MOVEMENT.md) also describes a standard-library check on two summary files.

The [original two-page comparison](PAGE_ONSET.md) applies both starting times in a single batch on the original document questions. Use `python -m analysis.page_onset` to recover the transitions under partial or exact credit for Qwen 7B and SmolVLM2, the common resampling family and the independent checks for repeated references.

Use the [five-reading comparison](NEUTRAL_PAGE.md) to switch between equal totals per image and equal multipliers per key. Run `python -BS compare_five.py --photos` to recover the overall and correction counts and change the reference with both candidates fixed. Use `--pages 7B --ratio 3` in place of `--photos` for the original document questions at a smaller skew. Run `python -m analysis.neutral_page` for the two reader configurations, both quotas, two grade families and sensitivity checks.

## Reuse or fetch new features

Run the following from this directory with the same Python installation.

```sh
python -BS verify_selection.py --readings
python -BS extra_example.py
```

The first check reproduces the selection from numeric scores and the known question order before it opens any grade tables. It then checks the decisions stored with the measurements. Reusing a decision in several experiments explains why there are more comparisons than original choices. The [selection guide](SELECTION.md) distinguishes annotations used to construct the inputs from information used for ranking.

The second check reads anonymous grades from the receipt intervention and the two-page reader after the full document scan. For receipts it prints the gain counts at each width and their intersection. The five effects follow the order in [the prefix study](HISTORIES.md). Each is scaled by the full number of requests. The [menu check](ITEMS.md) examines sensitivity to repeated item names. It also identifies exclusive successes and failures at 384 sites for the [four-way comparison of repeated sources](EQUAL_SOURCES.md), and shows changes behind equal totals. The [response tables](RESPONSES.md) and [opposite source assignments](COPY_ORIENTATION.md) cover all cases.

For documents it reconstructs the best of 18 reuse choices on each input from the recorded grades. This maximum uses the answer key. Compare deployable settings individually. The [document comparison](FETCH.md) gives the sampling weights, fixed alternatives and simultaneous limits. The [missed-credit analysis](MISSED_CREDIT.md) checks which shortfalls persist under regrading of tied or capped calls. Use the full procedures for any uncertainty or sign claim.

## Reproduce the wider analysis

For the score tables, use Python 3.11 or 3.12 with assertions enabled and run commands from this directory. The analysis runs offline on CPU. The main tables need NumPy. The optimization tests also need SciPy. It uses the anonymous records under `data`. No checkpoint is needed.

```sh
python verify.py --strict
python -m pip install -r requirements-search.txt
python -m analysis.core
python -m analysis.core --exact
python -m unittest discover -s tests
```

The verifier uses the standard library to check the file manifest, compressed records and staged program digests. Strict mode also rejects unlisted files in the source and data inventory. The first analysis reconstructs selection from separate preview outputs, checks the recorded directions and recalculates the main contrasts and grouped intervals. The second repeats them with trimmed, case-insensitive exact matching. Some optional tests require additional dependencies. Install the packages in `requirements-regrade.txt` for image and index checks. Keep fresh inference output under `work`, separate from the archived grades.

Use `--only receipts`, `--only original` or `--only reference` to request one set of tables. Append `--json` for full-precision values. The default report displays points on a 0–100 scale. The JSON stores fractions. Percentages of retained sites and percentage-point changes in an answer score have different meanings.

| Reading | Retained locations | Nominal coefficient sums |
|---|---|---|
| B | Equal | Equal |
| M | Equal | 7 to 1 |
| C | 7 to 1 | Equal |
| O | 7 to 1 | 7 to 1 |

The first number in a ratio belongs to the predicted image. Each image uses the same internal ranking across the four readings. Every surviving key in one image gets the same multiplier, its assigned sum divided by its surviving count, from the question through decoding. The sum of multipliers controls an input to softmax. Actual attention also depends on key and query content. At a fixed total, changing counts can change both retained evidence and prefix contextualization.

For overall performance, **O minus B** measures the net score change and **M minus C** compares the two individual changes. On the gains alone the signed comparison counts M minus C only where O passes and B fails. An endpoint change in M minus C is a difference of differences. It does not measure the accuracy gain of a compression method. For native totals, the multiplier on every retained key in B and O is one. Fixing the total across widths changes their overall scale relative to text too.

## Which intervention recovers a particular answer?

Run `python recovery_audit.py example/recovery.txt --summary` to try the [four-column check](PORTABLE.md) without dependencies. The same guide shows how to examine all four widths, account for which requests enter and leave the gain set, divide by gain mass and test alternative partial credit scales.

The [four grades on each request](REPORTING.md) can answer a question that all paired comparisons together can leave unresolved. A [worked example](SIGNED_GAIN.md) gives sharp bounds and two binary tables with the same aggregate comparisons and per-pair scores. The [full comparison](OVERALL_RECOVERY.md) reports agreement between the overall and recovery signs on all distinct measured widths. A [priority swap](PRIORITY_RECOVERY.md) assigns the same two ranking rules to opposite images. [Cross-width bounds](WIDTH_LINKS.md) show what a separate table at each budget can tell us about switches between the two isolated winners. The [output checks](OUTPUTS.md) ask whether the two intermediate interventions exchange the same wrong and right responses as the width changes. Their strictest test uses token identities only in the execution for which they were saved. The [numeric comparison](RESPONSE_TOTALS.md) checks both displayed amounts. The [strength comparison](MATCHED_CONTROLS.md) lets the competing intervention take its best outcome on each request among nine available allocations.

For a selected question with a stable switch at a 7-to-1 allocation, the [integer grid](DENSE_OBSERVATIONS.md) shows why nine choices cannot establish that only one type of control can recover an answer. It includes both execution layouts, all misses and the extra solutions.

### Which changes require linked requests?

Use the [permutation comparison](REMATCHING.md) to separate the observed switches from those already required by the margins. Compare M alone, joint success and any M success on the same set of common gains. In the [document comparison after a scan](RETRIEVED_CONTROLS.md), the contrast on gain thresholds uses the full input denominator. The two checks are retrospective. Neither changes the choice of page or the recorded answers.

```bash
python -m analysis.rematching
python -m analysis.retrieved_controls
```

## Reusing visual decisions across questions

The [full-document census](CENSUS.md) measures every page for 2,393 requests. The [common-page comparison](COMMON_PAGE.md) asks how well one page in hindsight could do. The [two-request study](ORDER.md) assigns a different weight to the initial supplier. Both studies use the same measured answers.

An allocation can help the question that selected it yet behave differently when another question inherits it. Here a selector sees only the displayed pixels and its current question. A reader always answers the recipient’s own question. Page annotations define some cohorts and enter offline checks. They never direct the selector. The physical comparison counts the visual positions seen by the language model on each pass. It accounts for text and for actual reuse of stored states separately.

| What to reproduce | Guide |
|---|---|
| Change which question supplies a decision on original MP-DocVQA pages | [Matched questions](QUESTION_MATCHING.md), [one preview per pair](ONE_PREVIEW.md), [wider alternatives](BALANCED.md) |
| Change how the same four questions are paired while keeping the marginal inputs and total cost fixed | [Schedules and controls](ARRIVALS.md), [shared references](REFERENCES.md), [attainable additions](REFERENCE_MENU.md), [short-score matching](PROXY.md), [a final period](ENDMARK.md) |
| Hold every unordered pair and each role frequency fixed while changing only which question comes first | [Three- and four-question diagnostics](ORDER.md), [integer session lists and certificates](EIGHT_SESSIONS.md), [worst second answers](WORST_SUPPLIER.md) |
| Hold the joint selector counts fixed while changing partners | [Matched workloads](MATCHED_WORKLOADS.md), [reuse across execution paths](WORKLOAD_TRANSFER.md), [match by question text](QUESTION_GROUPING.md) |
| Move to full documents with physical pages | [Localization and mapping](DOCUMENTS.md), [pilot and original cost gate](DOCUMENT_ANSWERS.md), [all-page answers](CENSUS.md) |
| Compare page choice, within-page priority and real prefix reuse | [Locations](LOCATIONS.md), [two-request sessions](SESSIONS.md), [independent page caches](PAGE_BANK.md) |
| Identify what a fixed table can tell us about another selector | [Transfer at fixed quality](TRANSFER.md), [common assignments](COMMON.md), [localization floors](PAGE_FLOORS.md), [seven means and slot counts](MARGINS.md) |
| Decide what extra grades to collect from a log of selected actions | [Stopping rules](SELECTED.md), [unknown assignments and answers](VOTE_AUDIT.md) |
| Check whether page labels alone can force a direction | [Annotation releases](ANNOTATIONS.md), [full documents](DOCUMENTS.md), [shortlist examples](SHORTLISTS.md) |
| Evaluate order sensitivity without enumerating every schedule | [Partner swaps](PAIRING.md), [four-request switches](FOUR_REQUESTS.md), [what counts retain](CHOICE_COUNTS.md) |
| Compare the reuse of scores and the reuse of final decisions for explicit instructions | [Receipt instructions](CUE_REUSE.md) |

The letter O has two local meanings. In the support and attention tables it means both changes together. In the reuse tables it means a predicted decision from a different question on the same display. The [schema](SCHEMA.md) describes the first convention and [the arrival guide](ARRIVALS.md) defines the second.

## What the panels measure

* **Original matched widths.** There are 136 VQA photo pairs with constructed referring clauses, 36 CORD receipt pairs with constructed questions and 173 connected components of original two-page MP-DocVQA questions. Both Qwen2.5-VL readers use the 3B assignment in this sweep. They retain their own within-image ranking. Use [RATES.md](RATES.md) for all widths, two total conventions, allocation ceilings and their uncertainty.
* **Additional receipt pairs.** The training partition provides 186 disjoint image pairs and 1,488 requests. The checkpoints remain frozen. This is a within-dataset replication, with eight observations per pair. The [receipt guide](RECEIPTS.md) covers endpoint criteria, same-request switches, competing totals and repeated menu items. The [recovery tables](RECOVERY.md) separate overall accuracy from which interventions recover the same gains. Reference labels help construct the synthetic clauses and score the answers. Actual selection uses the visible cue and preview scores. All assignment errors remain in the estimates.
* **Separate reference executions.** The seven original reader and task combinations include a SmolVLM2 reader on documents. These runs include ordinary decoding, a larger balanced read that spends the preview allowance, and giving all retained sites to the chosen source. Their reader-specific preview policy on the constructed tasks differs from that of the matched sweeps. Use [SCHEMA.md](SCHEMA.md) for the field definitions and `python -m analysis.ordinary` for the measurements.

The constructed pairs do not report standard leaderboard scores. Photographs use normalized agreement with a designated answer supported by at least five annotators, receipts use parsed total accuracy and pages use ANLS with a 0.5 inclusive similarity threshold and zero credit for an empty prediction or the reserved word `none` after lowercasing and trimming. Scores average requests within a group, then groups equally. The intervals resample intact groups and cover the specified comparisons within each family. They do not adjust for the entire exploratory research process.

## Apply the test to a new allocation

The [four-reading protocol](PROTOCOL.md) gives a small implementation and CSV interface. The first example needs only Python. The other examples use NumPy.

```sh
python -m example.four
mkdir -p work
python -m example.diagnose export rktrain3 --schedule fixed > work/receipt.csv
python -m example.diagnose check work/receipt.csv
```

The generic checker computes intervals over its own set of contrasts. Its estimates can agree with a targeted test and have different intervals. Keep a stable pairing across all budgets. A source with no surviving key cannot receive positive attention by reweighting.

## Reconstruct predictions or examine additional controls

The [inference guide](RERUN.md) specifies inputs, validation, optional downloads, command plans, decoding and regrading on a single GPU. An available command describes a supported run. It does not certify a completed experiment. The included anonymous grade files and their checksums identify the measured outputs. Development checks, post-selected counterexamples and evaluation cohorts have distinct roles.

| Question | Reading and analysis |
|---|---|
| Are ordinary allocation curves sufficient in a static head? | [Exact recovery and counterexamples](IDENTIFICATION.md) |
| Can two priorities give the same conventional answers? | [Fixed-width controls](EDGES.md), `analysis.all_counts`, `analysis.endpoint_replay` |
| Can the other control catch up with a better choice of direction? | [Assignment and finite alternatives](ASSIGNMENT.md) |
| What if the allocation ratio changes? | [Matched and mixed ratios](STRENGTH.md) |
| Can a rival tune the ratio consistently across transformations? | [Swaps, negation and uncertain grades](CONSISTENCY.md) |
| Is moving attention between images different from moving it between vision and text? | [Prefill share transfers](SHARES.md), [reference probabilities through decoding](COMMON_SHARE.md) |
| What changes when one image expands? | [One image at a time](SIDES.md), [visibility and expansion](GROWTH.md) |
| Does the response track which content was inserted? | [Content replacements](DONORS.md) |
| Does the finding transfer to a different spatial ranking? | [Geometric priorities](GEOMETRIC.md), [reflected tie orders](GRID_TIES.md) |
| Does the same spatial coverage curve give the same evidence? | [Completions, area and tied choices](SUFFIX.md), [equal distance histories](COVERAGE_HISTORIES.md), `analysis.plateau`, `analysis.area` |
| What if the two images are encoded together? | [Paired vision and decoding controls](ENCODING.md), [same-slot partner replacements](PARTNER.md) |
| Can priorities convey the source decision at equal counts? | [Assignment and reversal](MIXED.md), [ordinary and split gaps](MATCHED_GAPS.md), [original two-page questions](DOCUMENT_MIX.md), [question controls and regrading](GALLERY.md) |
| How much does the question used for page selection matter? | [Borrow a question from the same pages](QUESTION_MATCHING.md), [eight fixed page rules](PAGE_ONLY.md), [one preview for a set of questions](ONE_PREVIEW.md) |
| When do opposite questions require different masks? | [RI-Prune equations and the cost of a shared choice](ORDER_CONTROL.md), [four-question mask limits](DISPLAY.md) |
| How much work is needed to verify the sign of an effect? | [Finite-population audit](SAMPLED_AUDIT.md), [measured overhead](AUDIT_TIMING.md) |
| Which aspects of a mass correction matter? | [Controlled weighting variants](CORRECTIONS.md) |
| What changes when two charts trade places? | [Order, actual masks and question provenance](ORDERS.md) |
| How much does a preview cost? | [Choosing preview width](PREVIEW.md), [resource accounting](SERVICE.md), `analysis.priced_menus` |

## Sensitivity of the one-image increments

In the [independent expansions](SIDES.md), the original 57 contrasts compare the effect of the assigned sums on the average of two increments. The first holds the selected image at its low count, the second at its high count. For a separate comparison holding that image at its high count only, compute HH minus HL under each assignment, then subtract the equal-weight increment from the targeted increment. A positive value favors the targeted increment. This check arose after inspecting the main tables.

For each reader and grade rule the extended family of 60 includes the 57 original contrasts plus the high-count comparison on each of three tasks. The commands below compare the original 10,000 draws against the conditional bootstrap standard deviations in closed form and 1,000,000 draws for each critical value. The two sets of estimates use the same assignments and grades. Changes in the sign of a limit indicate sensitivity to finite simulation. The separate contribution analysis uses 63 estimates. Constant effects receive no sampling interval.

```sh
python -m analysis.side_precision --model 3
python -m analysis.side_precision --model 7
python -m analysis.side_precision --model 3 --exact
python -m analysis.side_precision --model 7 --exact
```

## Additional diagnostic plots

These plots accompany the full set of experiments. The paper archive has a separate check in `checks/exhibits.py` for the exact figures and tables in the PDF.

The first two figures use the primary score export from `analysis.core`. Other figures read their respective grade or geometry archives, except for the scalar example, which solves the static model directly. Each writes a PDF alongside a JSON record of plotted values and the input digest. Use an empty output folder under `work` to keep generated files outside the checked inventory. Font selection can vary by system.

```sh
python -m pip install -r requirements-plots.txt
mkdir -p work/figures
python -m analysis.core --json > work/figures/primary.json
python -m plots.retention work/figures/primary.json work/figures
python -m plots.contrasts work/figures/primary.json work/figures
python -m plots.preview_cost work/figures
python -m plots.probe_price work/figures
python -m plots.ratios work/figures
python -m plots.support work/figures
python -m plots.encoding_controls work/figures
python -m plots.page_transfer work/figures
python -m plots.sampled work/figures
python -m plots.tie_area work/figures
```

The aggregated `data/support.json.gz` contains only the deterministic coverage order and selection counts across all 372 images. On a fresh local rerun use `python -m rerun.frequencies --work work --data work/graded` after grading both receipt runs. Regenerate the support plot from locally graded receipt and geometry runs with `python -m plots.support work/figures --data work/graded`.

The retention curves use a fixed total of 384 in the additional receipt panel. The contrast plot shows the three original panels at one quarter of the combined grid. In that plot, ordinary and wider balanced reads use different final counts. The wider balanced read spends the equivalent of both previews on reading and charges no preview. The two interval families cover 486 and 112 contrasts respectively.

The ratio figure uses the repeated layout, including its own 7 to 1 observations. Each panel compares 96 and 384 retained sites with a fixed nominal sum of 384. Error bars cover a family of 20 contrasts per reader. Append `--models 3` to plot the smaller reader alone. The decisions are shared across readers.

The encoding figure uses the simultaneous family of 45 comparisons for parsed receipt amounts. The page figure uses the 240-comparison ANLS family on eligible requests. The sampling and area figures give [the cost of an audit](SAMPLED_AUDIT.md) and [the geometry of tied choices](SUFFIX.md).

## File boundaries

* `analysis` reads scores and aggregate signals. The methods for selecting an image can be replayed before grade access with `python -m analysis.choices --decisions-only`.
* `controls` and `example` implement small reusable interventions and score checks.
* `rerun` validates resources, stages the inference programs, plans their dependencies and derives compact scores from the resulting logs.
* `tests` contains numerical identities, small exact comparisons, negative tests and checks on bundled records.

Model weights, original images, source questions, reference answers and raw generated strings are outside this package. Use the source providers under their applicable terms. A new evaluation can differ with attention backend, arithmetic precision, batch layout and software version. Preserve such differences when reporting a rerun.

