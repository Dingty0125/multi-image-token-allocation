# Reading the grade tables

The files under `data` are local research records. Each compressed file contains one gzip-compressed JSON document. Record numbers are compact local integers. Prompts, generated strings, answers, original record IDs, weights and images are omitted. These files support analysis of grades and pairings. To change the metric or check unrecorded outputs, regenerate predictions from the corresponding inputs.

## Which observation is independent?

| Key | Source material | Reader | Sampling unit | Observations |
|---|---|---|---|---|
| `mheval3`, `mheval7` | VQA complementary photographs and a constructed source clause | Qwen2.5-VL 3B, 7B | 136 pairs | 1,088 requests per reader |
| `mceval3`, `mceval7` | CORD receipts with constructed requests for a total | Qwen2.5-VL 3B, 7B | 36 pairs | 288 requests per reader |
| `mppeval3`, `mppeval7`, `mppevals` | Unmodified two-page questions on a subset of MP-DocVQA validation | Qwen2.5-VL 3B, 7B, SmolVLM2 2.2B | 173 connected components | 834 records per reader in 184 galleries |

The photograph and receipt trials cross two display orders with two objects and two polarities. For row index `iteration`, integer division by 2 gives the object and the remainder gives polarity. The reference slot equals the XOR of these two bits and the display order. The original document arm uses the pages in the recorded order. Document `display` identifies a gallery within the table. Multiple questions can share a gallery. The 834 records correspond to 831 distinct inputs under equality of the ordered images and question tokens. Every record contributes to its component average, even when two records present the same input. The three readers share these components.

## Eleven suffix weights

`data/mass11/sweval7.json.gz` contains the [suffix sweep](SUFFIX_MENU.md) in canonical batch coordinates. Groups 0–135, 136–292, 293–518 and 519–692 give Familiar, Single, Two cues and the original wording of U. The fields use the eight-reading convention. Each example contains only `primary`. The top-level value `exchange = dev` reserves exchange for development. The first image in display order is the physical reference for the following coordinates. The second image gets the complement to 288 on each axis.

| Physical indices | First-image locations | Nominal prefix sum | Nominal suffix sums in index order |
|---|---:|---:|---|
| 0, 9 | 36 | 36 | 36, 36 |
| 8, 17 | 252 | 252 | 252, 252 |
| 11 | 36 | 144 | 36 |
| 15 | 252 | 144 | 252 |
| 1, 2, 10, 12, 3, 4, 5, 14, 16, 6, 7 | 144 | 144 | 0, 9, 18, 36, 72, 144, 216, 252, 270, 279, 288 |
| 13 | 144 | 144 | 144 |

Reverse the eleven-element list for a prediction of the second image. Use 8 and 15 for O and 101 when the first image is predicted and 0 and 11 otherwise. The three repeated rows must agree, and give no extra votes. In `links.json` the rows shared with earlier grids are 0, 4, 8, 9, 11, 12, 13, 14, 15 and 17 including the repeats. The four selected rows compared on each request correspond to 000, 001, 101 and 111.

## Matched site choices

`data/matched_s/mseval7.json.gz` contains the [matched site trial](MATCHED_S.md). It follows the preceding photo menu schema for group, input and per-call fields. The table below gives the physical rows for a prediction of display slot 0 or slot 1. In each case the grade is the one in that column of the primary batch, indexed from zero.

| Prediction | 000 | 001 | Keep | 100 | 101 | X | 111 | Z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 14 | 7 | 16 | 15 | 6 | 8 | 5 |
| 1 | 4 | 12 | 1 | 10 | 11 | 2 | 0 | 3 |

Rows 9, 13 and 17 repeat 0, 4 and 8 respectively. Give each request only one vote. `data/matched_s/links.json` records comparisons with each of the two earlier studies. The secondary comparison to eleven alternatives requires the menu link to be complete and free of discrepancies. All sixteen primary contrasts use only the new grades.

## Eight readings on text-matched photo pairs

The [three-change comparison](FACTOR.md) uses `data/factor/fxtext7.json.gz`. Its 226 groups each have two displays. Within a display, `iteration` goes through the two cues in sorted category order with presence then absence for each. The reference slot `annotated` can change across cues, polarity and display. The preview pair consists of scores in display order. The chosen slot is `slot`. The field `swapped` records which half of the batch came first in the primary layout. The other layout exchanges them. Both layouts are restored to canonical positions. The ten answers on the target determine the designated answer count `consensus`, and `minimum` takes the smaller designated count across both members.

Each of `primary` and `exchange` contains 18 entries for each score or flag. Take columns (4,14,2,5,7,15,16,8) for slot 0 and (4,12,6,3,1,11,10,0) for slot 1, in binary order from 000 through 111. Columns 9, 13 and 17 repeat 0, 4 and 8. The opposite allocation is 0 for slot 0 and 8 for slot 1. The bits govern the count split, nominal prefix split and nominal suffix split. This grid differs from other 18-row studies.

The binary grade is `score`. The number of nonempty human answers matching a normalized prediction is `votes`. The decision count is `length`. The flags `first` and `tie` mark a first-step and any active top tie respectively. The flag `cap` means no stop by decision 24. For `layout_diff`, a 1 marks disagreement in decoded answer, length, cap, first gap, first tie flag, binary grade, active token IDs, active gaps, any tie flag or first-logit digest for the correspondingly named field. Each record has a single predicted slot shared between layouts.

## Completing the same grid on Familiar and Single

The [complete comparison](EIGHT_CHOICES.md) uses `data/complete/fppair7.json.gz` with the same 18-column and flag conventions as the text-matched study above. Groups 0 through 135 are the 136 Familiar pairs with eight requests each. Groups 136 through 292 are the 157 Single pairs with four requests each. The two display orders come first in the grouping, followed within each by cues in the original order, with presence then absence per cue. The forecast uses the larger score for presence or smaller score for absence with the first displayed slot breaking ties. Each of the 1,716 rows has exactly one predicted direction and two execution orders. Only one order contributes to each estimate.

The accompanying `data/complete/links.json` summarizes the comparison with the two earlier paired photo executions. Each key in `primary` or `exchange` has the form `sabcdef>tuvwxyz`. The left and right sides give the old and new predicted slot followed by grades for 000, 001, 011, 100, 110 and 111 in that order under each prediction. The value counts requests. In `counts`, `rows` and each unqualified field difference count corresponding physical rows over **both** orders. The fields prefixed with `selected_` use the six indices at the old slot in both passes. `changed_selected_vectors` instead compares the two six-grade vectors under their own slots over both orders. Preview comparisons count one score pair per cue and display, with `slot_drift` counting each request once. No answers or token sequences are needed for the numerical calculator.

## Sharing one selection word

The [shared-word control](HINT.md) uses `data/hint/hteval7.json.gz`. The same physical columns and flag conventions apply. Each of 174 groups has two orders (`display`), one cue with presence then absence (`iteration` 0 and 1), then four strings per request. For `word` = 0, 1, 2, 3 these are the original, unknown, first and second. They retain the original user prompt, with a single LF after any additional field. Each group of four repeats the identical target, slot and two preview scores. The two polarities share the scores. The 2,784 rows are 696 requests, with 174 independent resampling units under the study assumptions. Do not resample by row.

Use the prediction `slot` (0 or 1) to select word `2+slot` for the predicted field and `3-slot` for its opposite. In either case select the eight columns by `slot`. Never use `annotated` to choose a word or column. In this study, the designated vote counts and minimum are across the two images of the same pair as above. The opposite word is true on a preview miss. Ties in the preview go to the first displayed slot. Ties during answer generation are recorded separately. The earlier nine-row command comparison uses [the matched command records](#matched-readers-and-commands) and a different prompt.

## Grids

In `grids/*.json.gz`, each record in `examples` has a `group` for resampling. Both `slot` (preview decision) and `annotated` (reference slot) are zero based. They can differ. The photo and receipt grids use the preview of their own checkpoint. The document grids all reuse the same 3B choices. The ordered list of score pairs in `preview.json.gz` suffices to recover those choices by taking the larger value, with a tie going to the first page.

Columns 0 through 8 of `score` form a 3 by 3 grid in row-major order. The rows index the physical fraction assigned to the first display slot. The columns index its nominal fraction. Each fraction takes the values 1/8, 1/2 and 7/8. The total is 288 for controlled photographs and receipts, 384 for native document pairs. Nominal fractions specify sums of attention multipliers before content-dependent logits enter the softmax.

| Name | Physical fraction for the chosen image | Nominal fraction | Column if slot 0 wins | Column if slot 1 wins |
|---|---:|---:|---:|---:|
| B | 1/2 | 1/2 | 4 | 4 |
| M | 1/2 | 7/8 | 5 | 3 |
| C | 7/8 | 1/2 | 7 | 1 |
| O | 7/8 | 7/8 | 8 | 0 |
| X | 1/8 | 7/8 | 2 | 6 |
| Y | 7/8 | 1/8 | 6 | 2 |

Only documents have columns 9 through 12. Columns 9 and 10 keep the entire budget on slot 0 or 1. Columns 11 and 12 keep the balanced physical mask and suppress the other page's direct visual keys from the first question word onward. All five actions in the balanced-position ceiling use columns 3, 4, 5, 11 and 12. This ceiling uses outcome information. It covers just these actions.

* `score` is binary normalized correctness on photos, binary parsed amount correctness on receipts and ANLS on documents. For documents the script lowercases and trims strings, excludes empty predictions and the reserved literal `none` even when the latter is a reference, and retains the best normalized similarity when it is at least 0.5. The field `strict` changes this last comparison to greater than 0.5. `exact` uses trimmed, case-insensitive string matching, with the same sentinel exclusion for documents.
* `cap` marks generation at the token limit. `baseline` follows each file's named `columns`. The supplied baselines were computed in separate execution paths. In particular, the unpreviewed document `equal` arm has 768 reader positions. The two-stage grid uses 384 preview positions plus 384 reader positions. Equal counts here need not imply equal latency.
* For photos and receipts, `whole_prefix` starts the intervention earlier, `ordinal` uses a command naming the previewed slot, and `bare` removes the source clause. The optional photo `consensus` field averages agreement with held-out annotators.
* For documents, `plain` contains the five ordinary anchor scores and `input_group` identifies equality of ordered pages and tokenized questions. `unmarked` excludes questions containing a short list of position words for a sensitivity check. It does not establish invariance to reordering.
* `changes`, `raw_changes` and `alignment` use the order M, C, O, X. They describe changes between the two orientations after task-specific normalization, changes after trimming and case folding, and signed agreement with the two corresponding isolated-image predictions. The isolated predictions can be wrong.

`analysis.grids` uses the bit order B, M, C, O for joint success patterns. Under a continuous grade, use the same threshold for all four grades and integrate over thresholds from zero to one. `analysis.advice` also reports separate binary joint-success tables for opposite requests. Its `patterns` use B, C, M, O in that order.

## Matched readers and commands

* In `advice`, `d` is the preview, `slot` is the annotated source and `tie` records tied preview scores. The fields `text`, `bare`, `advice` and `label` are separate anonymous equivalence classes. A command changes with the predicted ordinal. `ordinals` holds both command grids against the requested answer. `rival` holds the chosen command's grades against the competing answer. An empirical text ceiling sums the largest answer count in each equivalence class.
* In `transfer`, each pair has two orders. The `reads` axes are reader, saliency source, ordinal command, grid column and display-slot reference. The first two axes each range over 3B then 7B. The grid includes columns 0 through 10. `routes` contains the two preview checkpoints' decisions for four requests and the four named rules. The conflict diagnostic points the unequal quota or weight away from the commanded slot. Its score is the rival match rate minus the commanded match rate, which can range from −1 to +1.
* In `wording`, `reads` crosses nine command strings with eleven doses. The four templates each appear with both ordinal commands and are followed by one prompt with no referring phrase. Dose column zero is neutral. Each pair of subsequent columns favors slot 0 then slot 1 at ratios 3, 7, 31, 287 and direct suppression. The development winner uses only unweighted development grades.

## Ordinary answers and matched comparisons

In `ordinary`, every entry in `scores` is [primary grade, exact grade, generation cap]. Ordinary anchors retain K/2 or 7K/8 positions on the chosen image, or K/8 for the opposite case. The three `string_drift` indicators correspond to balanced, selected, and opposite. These compare decoded strings across execution paths. A direct `equal` call spends K+P reader positions where P counts both previews. A reader that does not need the preview is charged only for what it uses. The extra cost of feature extraction, projecting attention scores, or running a different checkpoint cannot be inferred from this count.

The [reserved response table](GALLERY.md) lists anonymous numerical changes for treating `none` as ordinary text on the two-page ordinary panels. Row and physical column numbers are zero-based. Each entry supplies the new ANLS and exact values at a location previously scored zero. A canonical digest binds the adjustments to the original ordered records.

The `period` table regrades document predictions after ignoring one terminal ASCII period on each side. Rows contain the 13 grid outcomes followed by the dense, ordinary hard and direct equal answers. Each cell contains a terminal flag, original and modified exact grades, original and modified ANLS, and a cap indicator. The original grades define the primary findings.

In `matches`, the two entries of `direction` give the M minus C grade in each of two conditions. A sign of zero can arise when both answers are right or both are wrong. The `reader` and `rank` tests pair two checkpoints at fixed priority and two priorities at fixed checkpoint, respectively. The `route` and `reference` tests vary the referring clause holding the underlying task and target fixed. Only `route` requires matching predicted slots. The `timing` comparison starts the weighting with the text or earlier in the image sequence. When a pair varies the reader or the priority rule, 0 and 1 for the fixed index mean 3B and 7B. Match flags are nested from identical grades to exact archived strings with equal lengths and truncation flags. The original factorial runs did not retain all generated token IDs.

## Fixed-reader adjacent exchanges

The two files `neighbor.json.gz` and `joint.json.gz` describe one deliberately selected input. Both use the same second original image as the target, Qwen2.5-VL-3B, two orders, an ordinal instruction and 288 retained positions out of 768. Each order has four priority policies. Bit zero selects the exchange at 144 target sites, bit one the exchange at 252 target sites. The pair of lists in `ranks` follows the original images. A scalar `side` repeats for both exchanges. A vector assigns one image per exchange. Only sorted retained sites are supplied to the reader.

Each trace is [anonymous sequence ID, normalized grade, exact grade, capped, first top-two gap, smallest gap through stop, length]. IDs are local to an archive and compare generated token IDs through the first stop, literal text, length and cap. They do not encode probabilities. A gap of zero flags a numerical tie. `curves` contains all 289 ordinary answers, with index equal to the target count. `split` is the controlled math path. `plain` is the unweighted one-shot pass. `trials` contains the single-row execution, joint batch and reversed batch. The controlled rows are B M O C, different from the joint-success bit order in the grid files. `historical` records a separate replay on the original learned saliencies. Only four cells are used for the decisive margin check. Ties elsewhere in a curve are counted separately. A fixed reader means one checkpoint and specified execution path throughout a comparison.

In `all_counts.json.gz` the two axes count the retained sites in their original source order. Only the inputs that can differ across permutations are recorded. The ordinary answer observed on all other inputs need not be known to certify that those policies cannot differ there. For a single changed boundary the two responses correspond to bit values 0 and 1. At an intersection four responses follow policy order 00, 01, 10, 11. A minimum of `null` indicates observational ambiguity after every listed ordinary measurement. A minimum of zero indicates the corresponding label is already constant. These are minima over fixed sets of measurements on four known alternatives, conditional on the answer tables.

## Retaining sites on a second image

`data/hard_photo/hfeval7.json.gz` follows the matched site schema with physical rows 10 and 16 reassigned from 100 to Hard. The [allocation table](HARD_ALLOCATION.md) gives both orientations. `data/hard_page/hpeval7.json.gz` and `data/hard_page/hpevals.json.gz` use the same positions. For documents read `score`, `exact` and the flag arrays directly from the record. Each of the three repeated input IDs has two reference records. Use the recorded group for weighting. `links.json` in each directory summarizes common physical rows across executions. `earlier_links.json` on photos and `native_links.json` on pages compare earlier readings of the same policies.

The [replacement export](REPLACEMENTS.md) gives one row per reference, keeping the earlier and later batches separate. B denotes 000, O denotes 111 and Hard has no partner sites. Some analysis files abbreviate Hard as H. The signed difference H in the width comparisons is a separate statistic.

## Order controls

The `orders` files have two grades per original question for each named arm, in original and reversed order. The `source` field indicates where the reference image appeared originally. Align those grades by source slot before computing the second-minus-first gap. The equally weighted mean, the mean of question-level minima and the smaller of the two slot averages are different quantities. `overlaps` contains counts from physical masks after mapping positions back to the original image and grid coordinates. The integer unit is one location, regardless of the number of transformer layers that processed it.

## Inference

Unless the analysis specifies request weights, point estimates give each complete group equal weight. The eight-choice photo mixture uses one unit per request, with pairs kept intact in resampling. Paired resampling keeps all its requests and readers together, with independent streams for different datasets. In the eight-reading study each of the two separate six-count families uses exact integer radii with at least 119/120 empirical coverage per count. The 95% lower bound applies within each family and subset. There is no simultaneous guarantee across subsets or families. In analyses reporting maximum-standardized intervals, a 95% simultaneous interval is calibrated using the maximum absolute centered bootstrap difference standardized by each column's bootstrap standard deviation over the named family. Constant sample columns receive no such interval. A family covers its listed contrasts. The many exploratory decisions that led to these checks are outside that coverage. Sign-flip checks are sensitivity analyses under a symmetry assumption. Neither statistical resampling nor replaying a grade table adds an independent generation seed.

## Independent suffix weights and improvement overlap

`data/split_weights/tweval7.json.gz` uses the Hard photo format. Boost replaces Z at columns 3 and 5 and Mask replaces 001 at columns 12 and 14. The other fourteen physical rows retain their specifications. Nominal suffix sums are independent. Use the [four-cell map](SPLIT_WEIGHTS.md) after undoing the layout exchange. The adjacent `links.json` gives counts of comparisons with the prior Hard and matched schedules. Preview mistakes and shared-error membership use each batch's own readings.

The [overlap study](SITE_CREDIT.md) reuses the Hard photo and page records only. It takes O, Z, Hard from columns 8, 5, 16 for the first prediction and 0, 3, 10 for the second. G counts the positive part of Hard minus O. These gains differ from the gains of O over B elsewhere. Exact rational amounts in the linked analysis are strings. Interval inputs in its photo family are integer counts. Page family limits and radii are rational strings on a 100-point scale.
