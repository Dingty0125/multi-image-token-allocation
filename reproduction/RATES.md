# Replaying the retention and allocation tests

Run the following commands from this directory using Python 3.11 or later. Python's standard library suffices for point estimates, sensitivity bounds and the selected examples. Install the pinned NumPy package in `requirements-analysis.txt` for simultaneous intervals and paired sign flips. Use a normal interpreter with assertions enabled.

```sh
python -m analysis.rates --model 3
python -m analysis.rates --model 3 --joint
python -m analysis.rates --model 3 --joint --exact
python -m analysis.rate_inference kheval3 kceval3 kdeval3
python -m analysis.endpoints --model 3
python -m analysis.endpoints --model 3 --exact
python -m analysis.persistent_gains kheval3 kceval3 kdeval3
python -m analysis.endpoint_replay
python -m analysis.rate_limits --include-first-ties
python -m analysis.route_envelope
python -m analysis.route_envelope --unknown union
```

## Matched reader comparisons

```sh
python -m analysis.choices --decisions-only
python -m analysis.choices --json
python -m analysis.rates --model 7
python -m analysis.rates --model 7 --joint
python -m analysis.rates --model 7 --joint --exact
python -m analysis.rate_inference kheval7 kceval7 kdeval7
python -m analysis.endpoints --model 7
python -m analysis.endpoints --model 7 --exact
python -m analysis.persistent_gains kheval7 kceval7 kdeval7
python -m analysis.matched_effects --full
python -m analysis.matched_effects --literal --full
python -m analysis.priced_menus --full
python -m analysis.priced_menus --literal --full
python -m analysis.priced_precision --full
```

The first command reconstructs the directions before consulting grades. The next compares them with assignments in the grade files. In the retention sweep both readers use the 3B direction. Other experiments involving separate previews on each reader have their own records. The 7B run also uses the 7B visual ranking within each image. An observed difference between readers includes both of those model-dependent computations.

Use `matched_effects` for a single set of 486 comparisons, pairing the models and actions by group. In each of three tasks, two readers and nine settings there are six two-cell differences, the interaction I = O − C − M + B and two averaged increments P = [(C − B) + (O − M)]/2 and A = [(M − B) + (O − C)]/2. Here P + A = O − B and A − P = M − C. Two settings average the four widths with uniform weight over each nominal-total convention. The other seven are individual settings. A mean over widths gives no guarantee at any particular width.

### Charging a single preview

The program `priced_menus` compares native-weight O(K) with B(K), then compares M(K), C(K), O(K) and three bounds with B(K + preview). Count visual positions presented to either decoder, including repeated positions. The preview costs 96 positions per question for the photographs or receipts, and 384 for pages. We do not amortize it across queries. Two different model sizes participate when the reader is 7B. This accounting provides no timing or memory equivalence.

For each request the `dir` bound is the better observed grade of O0 and O1. The `weight` bound maximizes over B, M0 and M1. The `all` bound maximizes over all seven grades. The assigned O can use only the preview. The bounds use the answers for retrospective scoring. Any selector returning one of these fixed answers has grade at most the corresponding maximum on this archive. Other reading widths, priorities, proportions, combined answers, alternative executions and different previews are outside the corresponding bound.

There are seven contrasts per width for 3 photo widths, 3 receipt widths and 2 document widths, for both readers, or 112 contrasts. Each family uses 10,000 resamples of complete groups, with one random stream per task. The seeds are 261219 for the 486 comparisons and 261220 for the 112. Each interval uses the 95th percentile of the largest absolute deviation standardized by each column's bootstrap standard deviation. Constant columns have no interval. Each `--full` command emits a single scoring family. The option `--literal` selects the exact-match field `exact` for the two joint programs. The `rates` and `endpoints` modules call this option `--exact`. The literal-score runs form separate families. In the JSON, `est`, `sim_lo`, `sim_hi`, `lower` and `upper` are fractions. The last two fields bound the sample estimate under arbitrary changes to capped or first-step-tied results. They have no resampling interpretation.

The optional `priced_precision` command checks numerical sensitivity of the 112 primary intervals with a million resamples and the exact conditional standard deviation of a resampled mean. It lists every sign change relative to the 10,000-draw calculation and retains the original results. The upper endpoint for the seven-action menu at 192 positions on 7B documents is within 0.03 points of zero in both calculations. Treat this comparison as borderline. The more restrictive two-direction bound is the one used for the substantive conclusion.

### Reconstructing the arrays from inference logs

After setting up the GPU environment and cached assets, run these commands from the code root. The first line prints a dependency plan. The second runs that plan on the GPU. Skip both if the required logs already exist in `work`. Commands ending in `--require-identical` compare a reconstruction against the bundled anonymous export. Omit that option for an independent run with different numerical predictions.

```sh
python -m rerun.jobs kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7
python -m rerun.jobs kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7 --run
python -m rerun.rates kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7 --require-identical
python -m rerun.rate_limits kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7
```

The third command reconstructs the rates and the fourth adds cap and tie flags under `work/graded/limits`. The analysis commands at the top read the data distributed in `data`. Keep those files separate from a fresh run.

## Rows and actions

The `data/rates/k?eval?.json.gz` files use one row per assigned request. The first wildcard is `h` for constructed photo questions, `c` for constructed receipt questions, or `d` for the source dataset's original two-page questions. The last wildcard identifies the reader size. Each reader uses its own visual priorities. Every retained-rate comparison here uses the 3B preview decision in `slot`. The annotated reference is in `annotated`. A miss is kept as a miss.

Each image starts with N visual sites. N is 384 for a photo or receipt and 768 for a document page. Each level retains K = N/4, N/2, 3N/4 or N physical sites out of 2N. A level holds seven grades in the order B, M0, M1, C0, C1, O0, O1. A digit indexes the displayed image receiving the larger share. Each column can be recovered from the assigned slot before consulting any grade.

| Action | Retained count in the selected image | Assigned coefficient sum in that image |
|---|---:|---:|
| B | K/2 | T/2 |
| M | K/2 | 7T/8 |
| C | 7K/8 | T/2 |
| O | 7K/8 | 7T/8 |

The other image receives the remainder. At any one physical count use the highest-priority sites from the same image, then restore spatial order. Retained locations have their original positions. After the image prefix, a key in an image with n retained sites and assigned coefficient sum m receives a logit offset log(m/n). Words and other non-image keys receive zero. These coefficients are positive and their total is T. Actual normalized attention probabilities still depend on query and key content. The interventions include the textual question, chat suffix and generated sequence. With T = K, B and O have unit multipliers. With T = N, the lower widths also change the overall scale relative to text.

The arrays contain four levels with T = K (`n1` through `n4`) followed by three levels with T = N (`f1` through `f3`). The last level coincides, giving 49 generations per request. `score` uses normalized accuracy against the designated VQA answer with at least five matching votes for the photographs, parsed total accuracy for receipts and the inclusive-threshold ANLS rule for pages. `exact` compares trimmed case-insensitive strings with the task references. The page scorer assigns zero for an empty prediction or the normalized string `none` on both metrics, even if a reference is `none`. Two page questions have such a reference. An inclusive similarity threshold retains a value of exactly 0.5. These are local scoring conventions. Arrays `changes` and `literal` contain three binary indicators per level for whether swapping the assigned slot changes the recorded answer under the corresponding equivalence rule, in M,C,O order.

## Uncertainty and diagnostic bounds

Average within each of the 136 photo pairs, 36 receipt pairs or 173 connected document components, then average groups equally within a task. A simultaneous family of 21 comparisons contains all seven level-specific M−C contrasts for each task. Each bootstrap draw preserves whole groups, including their questions, both displays where applicable, interventions and retention levels. The separate family of 24 contrasts within a task also measures the endpoint changes. Analysis files report fractions, while the tables in the paper multiply by 100. A simultaneous interval controls comparisons in its stated family. The exploratory sequence of analyses reuses examples and has no single global coverage guarantee.

The files under `data/limits` extend those rate arrays with `cap` and `tie`. A cap means the answer ran out of tokens without a stop symbol. A stop on the last permitted step counts as complete. The tie flag marks an exact tie between the highest two logits at the first generated step. These records contain no gap for later steps. The `--unknown union` analysis allows any grade from 0 to 1 on answers meeting either condition. Conditional extrema in `route_envelope` cover every reassignment with at most the recorded 3B number of incorrect raw choices. The implemented bound sorts weighted wrong-minus-right differences. The same reassigned choice is used at both endpoints. Fields starting with `independent_` instead allow separate choices under the same error limit at each endpoint. Duplicate model inputs can receive different choices in this relaxation. For photos and receipts the optional `coupled` field enforces a single image identity for the two orders of one cue and the complement for its negative clause. Its `violations` field counts preview disagreements with that additional restriction. A radius is a Hamming distance to a tie or change of sign in the realized table. A null means no assignment reaches this boundary. The radii always refer to the original grades. None of these extrema is a confidence interval or an executable predictor.

## Outcome-selected singleton replays

The selection in `flips3` requires B wrong and O right at both native endpoints plus strictly opposed M and C outcomes between those endpoints. The 16 chosen requests are nested in eight photo pairs. The development check `flipsm3` repeats the first selected request. It adds no independent evidence. The complete replay has 448 controlled generations and 128 direct controls. Historical comparisons use the 448 controlled rows only, as the previous grid lacks full generated token identifiers. Direct comparisons match token sequences through the first stop. Intermediate numeric gaps can differ. Within the full replay, the first integer of a trace is an anonymized equivalence class of the complete sequence through the first stop. Class numbers reset for each request. Compare them only within that request. The other entries store the primary grade, literal grade, cap, first-step gap, minimum gap and generated length. The JSON also records grade and string/length agreement with the older rate grid, and the direct execution control where its weights are one. Report every selected request. The tests in `strict_all` additionally require stable B and O token traces, the same orientation of the reversal at both low-end totals, positive gaps through stopping, no caps, and agreement with the relevant historical and direct controls.

