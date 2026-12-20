# What can survive a change of the visual prefix?

A balanced list U and a concentrated list V share a core R. This experiment changes the information attached to their extra positions, the visibility of those positions after the question begins, or the origin of the states that survive. The comparison uses the full [paired receipt task](RECEIPTS.md). The earlier 7-to-1 comparison and its [second execution](STRENGTH.md) use these same images and requests. The new analysis was planned after reviewing their outcomes.

## Reconstruct the comparisons

From this directory, with Python 3.11 or 3.12, assertions enabled and [NumPy](requirements-analysis.txt) installed, run the commands below. The first command reconstructs the slot for each request from the archived previews. The second checks the intervention logic on synthetic examples. The others use only the anonymous within-request records.

~~~sh
python -m analysis.choices
python -m unittest discover -s tests -p 'test_history*.py'
python -m analysis.history_exact
python -m analysis.history_paths 3
python -m analysis.history_paths 7
python -m analysis.history_transfer 3
python -m analysis.history_transfer 7
~~~

The readers share 186 receipt pairs, two display orders and four questions per display, for 1,488 requests per reader. Annotations construct the requests. Only the two scores from the frozen 3B cue preview and the question polarity choose a slot. We keep both equal-total pairs and all 16 preview errors. Each reader uses its own image rankings. No training uses these records in this study. Each image has 384 post-merger vectors. The preview sees 48 per image. Reader widths K are 96 and 384 across both images combined.

## Physical positions and assigned weights

The predicted receipt comes first in these counts. For the opposite orientation exchange the receipt roles. Choose by decreasing saliency, with the smaller original index breaking a tie, then restore the original raster order.

| K | Balanced U | Concentrated V | Intersection R | Sites unique to each list | Alternative replacements |
|---|---|---|---|---|---|
| 96 | 48 + 48 | 84 + 12 | 48 + 12 | 36 | 36 |
| 384 | 192 + 192 | 336 + 48 | 192 + 48 | 144 | 48 |

Suffix 0 on a column name indicates assigned sums 192 and 192. Suffix 1 indicates 336 and 48. Divide each by that image's visible count, take the logarithm and add it to visual attention logits in every layer and head from the first question token through stopping. Leave other logits unchanged. These multipliers do not set the realized attention distribution. Keep the original spatial and text positions.

| Columns before suffix | Physical prefill | Access from the question | Intervention |
|---|---|---|---|
| U, V | K | K | Original lists. U0, U1, V0, V1 are B, M, C, O. |
| hideU, hideV | K | 5K/8 | Set each outside-R visual logit to negative infinity and redistribute the assigned sums over R. |
| copyU, copyV | K | K | Replace all features outside R by features in R on the same image, retaining the destination positions. |
| hidecopyU, hidecopyV | K | 5K/8 | Mask outside R after the copy and prefill. |
| rotateU, rotateV | K | K | Within each extra list rotate the raster-ordered vectors by half its length. |
| altU, altV | K | K | Exchange the lowest-ranked extra vectors for the next available ranks on that image, at their actual positions. |
| UU, UV, VU, VV | K | 5K/8 | Gather only R and all nonvisual positions after prefill. First letter gives the origin of all surviving visual keys and values, second the nonvisual origin. |
| F | 5K/8 | 5K/8 | Prefill R by itself. |

For copies, the j-th extra position uses donor at index floor((2j+1)h/(2a)), where a is the number of extra positions and h the number of same-image core positions. Index both lists from zero in raster order. On U each core donor on the other receipt occurs three extra times. On V each selected donor occurs once more. Both copy operations change the feature-position association. Donor multiplicities differ. Permutations retain the multiset and change its alignment. Alternative lists at 384 can exchange only a third of the extra positions on V. To treat both sides symmetrically, the U alternative also exchanges 48 at this width.

Each width has two batches of 24 suffixes, one for each orientation, plus a batch of 20 compact reads. The two balanced B calls must agree. Count one when computing effects. There are 136 recorded decodes per request, 134 distinct new columns and 14 linked columns from each previous execution. This design specifies 202,368 generated responses per reader before deduplication. The historical columns are for comparison. Each compacted prefix still incurs the full prefill cost. A smaller count of visible keys says nothing by itself about runtime.

## Anonymous data

Files under `data/receipts/acctrain{3,7}.json.gz` contain 1,488 rows per reader. For row i, group is i divided by eight rounded down and display is the next bit above the two prompt bits. The slot is the preview decision. The annotated slot and same-total flag serve only for offline checks. Column names have the form `96.1.U1`, where 1 is the favored display slot. U0 always uses slot zero as a canonical column. Prefixes `I.` and `II.` mark the original and expanded executions.

The two grades are score for parsed amount and literal for a stripped case-insensitive match. A cap means no stop within 24 generated tokens. A tie means the two top logits agree at some generated step. First records the first step only. An end token in the last position is a stop. Text, amount, token sequence, first margin and complete gap sequence are equality classes numbered independently **within each request**. Equal class numbers in two different requests have no meaning. An amount of −1 marks a failed parse. Missing historical token, later-tie or gap information uses −1. The records omit answer text, token identities and receipt contents. The analysis checks both earlier panels by row before any analysis.

## Five contrasts per reader

At each width set g = (1−B)O. Let I be the product of the two g indicators, d = M−C and Δ be high minus low. Keep the same membership while changing the calls under comparison. All denominators include all 1,488 requests. The following are signed effects in points after taking the mean and multiplying by 100.

| Key | Contribution before averaging | Direction fixed before measurement |
|---|---|---|
| predicted_copy | g × (V0 − copyV0), low width | positive |
| other_copy | g × (copyU1 − U1), low width | positive |
| joint_attenuation | I × Δ[d − (copyU1 − copyV0)] | positive |
| physical_core | I × Δ(F1 − F0) | positive |
| prefix | I × Δ[(UU0 − VV0 + UU1 − VV1)/2] | either |

The primary family contains ten estimates, five per reader. The literal family repeats the same procedure separately. Use 100,000 paired bootstrap replicates, PCG64 seed 261349, each sampling 186 whole pairs with replacement. Share the resampled indices across all columns. Use the sample standard deviation of each replicate column. Take the 95,000th ordered maximum absolute standardized deviation across nonconstant columns for a simultaneous half width in standard error units. Constant contrasts have no interval. Counts in the primary output are in half-grade units. For each contrast let all capped or any-step top-tied calls take either grade, with one value per distinct call in that request. Recompute gain membership for each assignment. Independently enumerate the allowed changes to verify both attainable endpoints. Each bound applies to one contrast. Neither this check nor the bootstrap removes selection effects from earlier research.

For exact decisions, the `history_exact` module ranks the squared standardized deviations using rational arithmetic. For each column of integer replicate totals x compute V = n × sum(x²) − sum(x)² with n = 100,000. Apart from the common factor n(n−1), the squared deviations are (x−y)²/V for observed total y. If q is the 95,000th maximum of those ratios, a sign is resolved exactly when y² > qV. Equality leaves the sign open. The output includes the ratio, integer moments, counts below and at the critical value and any decisions changed from the floating reference calculation in `history_primary`. Use the exact entry point for reported results.

## Reading the paths

The paths output uses quarter-grade units for exact integer accounting. Points use the full denominator. For each grade and orientation, `paths` keeps the current effects and indexes them by the source of the gain sets. `histories` first indexes the source of the measured B, M, C and O, then the source of the conditioning sets. `both` means a gain at both widths. `delta` always means 384 minus 96 on a fixed set of requests.

* Subtract adjacent grades along U1, hideU1, UU1, F1, F0, VV0, hideV0, V0. The seven differences sum to M−C. The masked and compact comparisons can differ numerically.
* For the copy path subtract adjacent grades along U1, copyU1, copyV0, V0. This gives a different decomposition of the same total.
* Average the two within-origin weight contrasts and the two fixed-weight history contrasts to decompose UU1−VV0. At each weight the visual effect is half of (UU−VU)+(UV−VV), and the nonvisual effect is half of (UU−UV)+(VU−VV). They sum to UU−VV. The interaction is UU−UV−VU+VV.
* A forward history witness requires UU and hideU to succeed and VV and hideV to fail at the same weight. A forward tail witness requires the intact and rotated variants to succeed while the copy, the restricted read and F fail. Reverse exchanges every required grade. Report requests and distinct pairs, counting a request or pair once per union. The clear count requires no cap or tie in the necessary calls, including membership calls on common gains.

A changed response with the same grade remains a response change. A copy or mixed history is an artificial intervention. An effect on stored visual or nonvisual states cannot establish which original region contained the necessary answer evidence.

## Linking the three executions

The supplementary output from `analysis.history_transfer` contains complete request transitions and uses the same two grades and orientations. It adds no significance tests. State indices 0, 1, 2 and 3 mean neither intervention correct, C alone, M alone and both, in that order. In a transition matrix the row is the state at 96, the column at 384. The first key after `transitions` selects the source of the M and C grades. The second selects the B and O grades that define the gain sets. Signed counts use units of one grade. Entries, departures and changes on common gains sum to the difference of the high and low leads.

In `persistence`, the three bits of a code in order from least to most significant denote a switch in the protected, initial and expanded executions. Each uses its own gains. Minimum and maximum counts allow every capped or tied call to take either grade. The initial run only recorded ties at the first step. Each switch completely specifies eight grades and its bounds can be computed separately for each request. A forward count and a reverse count cannot necessarily reach their maxima together.

Under `probes`, the switch comes from the named execution. Readings of the successful control and its replacements always come from the protected run, even on a switch from an earlier run. Each 2 by 2 matrix encodes failure or success at 96 by failure or success at 384. For a forward switch the first control is V0 and the second U1. For a reverse switch they exchange roles. The 4 by 4 table `intact_by_replacement` crosses the two protected intact readings with the two protected replacements. Each axis codes twice the low grade plus the high grade. Entry [3][3] counts successes on all four calls. `clear_intact_by_replacement` also checks flags on all four and the source switch.

For each width and weight, the compact-cache histogram uses the four binary grades UU, UV, VU and VV from most to least significant bit. The first letter specifies the source of the common visual states. The second specifies the source of the nonvisual states. Codes 12 and 3 give the same change of grade with a change of visual source under either nonvisual source. Codes 10 and 5 give the analogous pattern for the nonvisual source. Agreement additionally requires hideU and hideV to match UU and VV respectively. A clear histogram cell checks all four compact grades and any grades used to choose the subset. A clear agreement also checks the two masked readings. A history witness tests only the two diagonals and two masked readings and can remain clear when a hybrid reading has a tie.

A union counts each request and physical receipt pair once across its settings. A clear union includes a request if at least one contributing setting has all its required calls clear. The two orientations use their own gain and switch sets. Shared calls can make this union a conservative lower bound under arbitrary regrading. Clear labels do not guarantee agreement between actual executions.

## Recompute from model outputs

Use the pinned [inference environment](RERUN.md), including both readers, and prepare the receipt inputs. Use a separate work directory for fresh results. The following plan is serial. Omitting `--run` prints the dependency order and model calls without executing them.

~~~sh
python -m rerun.inputs verify receipts 3b 7b
python -m rerun.inputs index receipts
python -m rerun.jobs acctrain7
python -m rerun.jobs accsm3 --run
python -m rerun.acc_check accsm3
python -m rerun.jobs accsm7 --run
python -m rerun.acc_check accsm7
~~~

Keep the inherited arithmetic for the initial cue scores, image embeddings and cross-checks against the earlier runs. The model worker requires PyTorch's `allow_bf16_reduced_precision_reduction` to be true initially. It disables this permission during all experimental reader calls and restores it afterward. Weights and the decoder inputs remain BF16. Explicit attention masks use FP32. The main measurements use math attention. The independent split implementation reconstructs all unit-weight controls on the development pair. It checks ordered embeddings, positions, causal masks, caches, logits, tokens, gaps and stopping against the experimental path. This is separate from the one-shot math check, in which every first-logit cosine must be strictly above 0.99. Preserve any error, including an unflagged numerical difference, and avoid combining outputs from different runs.

After both checks pass, the following commands run the paired study and grade it. The dependency planner checks existing completion records before reuse. The original closed calibration is excluded. Check free disk and available GPU memory first. Running the full plan without previous outputs also runs the historical dependencies.

~~~sh
python -m rerun.jobs acctrain3 --run
python -m rerun.acc_check acctrain3
python -m rerun.jobs acctrain7 --run
python -m rerun.acc_check acctrain7
python -m rerun.receipt_rates rktrain3
python -m rerun.receipt_rates rktrain7
python -m rerun.strength skytrain3
python -m rerun.strength skytrain7
python -m analysis.history_exact --data work/graded
python -m rerun.prefix_layout
python -m rerun.prefix_changes
~~~

The prefix layout command reads only the two pinned tokenizers, configuration files and archived original receipt prompts. It checks the full input lengths and reconstructs all 18 nonvisual prefix positions. The first 15 precede the first image. The other three are image-end, image-start and image-end markers. Within a common-length cache swap, the worker checks equality of every key and value before the first difference in the retained index lists. This covers the first 15 positions. The nonvisual intervention therefore changes at most three marker positions as a block. It cannot isolate the role of one particular marker.

The prefix changes command reads the worker's per-layer counters after the two archive checks. A stored key or value counts a changed position if any head and coordinate differs. Each reader has 186 pairs, two displays and two orientations per width. Four questions share the same history. Summarize the first layer separately, since its common positions must agree. The remaining counts index banks, layers and key versus value, without duplicating for questions or weights. The leading difference check against F compares a separate prefill shape and can register numerical differences even before the first differing visual position.

The model jobs create full outputs under `work`. Keep them private. Each successful grading command writes anonymized records under `work/graded`. Use `--require-identical` with the two final `rerun.acc_check` calls to test for exact equality with the included records. A new environment or batch layout can change the decoded strings. The earlier failed calibration and the one-operator diagnostic use private execution records. The procedure for a new measurement starts with the two protected development checks and their historical dependencies. It cannot recover the earlier unknown process setting.
