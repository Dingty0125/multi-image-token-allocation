# Assigning the priority list

On each of 186 pairs, both readers use the original signed 3B direction. Changing how positions are selected can encode that direction even with an equal physical budget. To test this, keep all eight requests per pair, including route errors. Use joint image encoding at BF16, with the two saliency lists computed by the corresponding reader on separate images. Use a fixed 24 by 16 grid per receipt, with spatial coverage starting at 183 (zero-based) and maximizing minimum squared distance. Take prefixes before restoring spatial order.

**S** means descending saliency, **G** means spatial coverage. In SG, the image indicated by the preview uses S and the other image uses G. Swap letters when mapping to display order if the preview chose slot 1. A balanced SG policy still does this swap. For each policy, compute both possible directions and score only the one given by the frozen preview, except in labeled sensitivities.

## Reads

At total width 96 or 384, direct unweighted batches use each displayed ordering SS, SG, GS and GG with B (equal physical counts), O0 and O1 (7 to 1 toward one slot). B always reads 48 and 48 or 192 and 192. O reads 84 and 12 or 336 and 48. Add both sole-source masks under each ranking, counting the identical pair only once at 384. This gives 16 low and 14 high rows. The preview and separate saliency pass add work. The number of retained keys alone cannot establish a latency advantage.

Split-prefix calls also vary the two sums of the multipliers over visual keys. See [the two total conventions](GEOMETRIC.md). A full schedule of 14 and seven outputs under each ordering gives 84 extra sequences per question. Together these are 114 sequences per request and 169,632 for one reader. In the full run, only the split calls force math SDPA. Direct calls retain the ordinary reader's SDPA dispatch. Equal native weights in split B and O give a batch and execution sensitivity. They are compared with the combined direct path. Compare the two high sole-source rows with the prior two-row generation and report repeat drift against earlier joint saliency and, where available, spatial results.

## Validation and scoring

See the [input and execution guide](RERUN.md). Development uses a separate pair and requires uncompressed stock checks for eight prompts, exact reversals of both batch types including initial logits, and 192 three-row and 192 combined comparisons against unweighted split anchors. The original criterion required each cosine to exceed 0.99. List answer and grade disagreements. Inspect traces, peak memory and historical comparisons for both readers before scaling. The joint-encoding experiment is a dependency.

The original 7B comparison failed the default threshold. On the first displayed example, prompt 0 and width 96, the third SG row gave a split-to-three cosine of 0.984540. The run stopped. A separate first-step comparison on the very same pair recovered the discrepancy. It found a second case at 0.979882 for the combined default batch, prompt 3 and width 384 with equal GG counts. Both first choices agreed on those two cases. The two default direct batch sizes also disagreed numerically even without the split. Matching first tokens cannot ensure matching full generations.

The 7B development entry now invokes a separate [matched control](rerun/programs/mixed_dual_run.py). The original [program](rerun/programs/mixed_run.py) is retained for the 3B development check and both full readers. Its original 7B development call can be attempted in a fresh directory after installing all parents. From that experiment's working directory with the staged programs, run `python -B mixed_run.py --cache cache/snapshots --source ezsm7 --out original7 --offset 0 --limit 1 --smoke`. A GPU, library or precision change can move every numerical comparison.

The matched check first records or verifies `mxdiag7.json` using the [diagnostic](rerun/programs/mixed_diagnosis.py) and checks the 64 banks in fixed order. It compares the three matched unweighted rows per bank to both default batch sizes and to both sizes with math SDPA forced for direct decoding. It checks the unchanged coordinate tensors, all five sets of first-logit hashes, first choices, the two default exceptions and the six first-choice disagreements to split across the references, exact reversals and the default outputs after math calls. The 48 additional sole-source rows have no corresponding split controls. The recorded event pattern is pinned for this specific validation. A different numerical event pattern requires separate review.

The revised criterion requires both sets of 192 matched math cosines above 0.99, all three-row math first choices matching the split and identical first choices on both of the default cosine exceptions. These criteria were chosen after examining those first steps. The original default checks still fail, reported by `registered_default_pass` and `sanity`. The separate `matched_control_pass` flag concerns only this dev pair and execution. Supplemental direct math answers never replace the ordinary or split grades. A sign reported for both executions must also agree on both native unweighted controls under the same frozen directions. The low fixed-total split has a shared visual offset and is excluded from that execution comparison.

```sh
python -m rerun.mixed mxsm3 mxsm7 --work work
python -m rerun.mixed mxtrain3 mxtrain7 --work work
python -m rerun.encoding eztrain3 eztrain7 --work work
python -m analysis.mixed --graded work/graded --json
```

For archived anonymous grades use `python -m analysis.mixed --json`. `analysis.mixed.summary` supplies per-reader counts, tied and capped outputs, replacement counts, direct-to-split differences and transition tables. Changes are per generated sequence before direction selection. Transition matrices use rows for the common or reversed rule and columns for the directed SG rule. State order is correct, rival, neither. Keep parse failures in neither. The rival family excludes only the two pairs sharing the same parsed amount. Coverage is 1,472 requests for each grade there and 1,488 elsewhere.

## Paired decisions

Use the following separate families for each grade, with both readers together. Keep eight requests, all contrasts and the readers paired in each resample. Report simultaneous 95% intervals using 10,000 resamples of whole pairs and the maximum absolute standardized deviation. Compute a sensitivity with 99,999 shared sign flips at pair level plus the observed assignment and Holm adjustment. Constant columns are descriptive.

| Family | Columns | Bootstrap seed | Sign seed |
|---|---:|---:|---:|
| Direct ordinary | 44 | 261251 | 261252 |
| Individual arms and M minus C | 70 | 261253 | 261254 |
| Correct and rival changes | 32 | 261255 | 261256 |

The ordinary family includes B(SG) and O(SG) against their three alternatives at fixed counts. Each needs positive simultaneous lower bounds against all three to claim an advantage from assigning the two priorities in that direction. B(SG) is also compared with O(SS) and O(SG). Both SG rules are compared with each distinct sole-source alternative. The source family includes fixed-total low, high and changes for all four settings, each change of priority relative to SS, SG minus GS and the interaction. Also check SG and GS versus SS separately for M and C at both widths. A change in M minus C alone cannot locate an effect on the smaller physical set. Use only a corresponding individual contrast for that claim.

The probability of a mistaken prediction can depend on the question. Reversing every predicted direction gives the other endpoint of a randomized reversal curve. For targeted mistakes, compute each policy gap under the annotated direction and its opposite. For any given number of allowed errors, subtract the largest positive losses up to that number from the all-correct gap. This lower bound is sharp over unrestricted routing tables because these losses add across requests. This uses labels for diagnosis only. It does not estimate the error pattern of another detector. Adverse grade bounds separately allow arbitrary grades for responses with a cap or any-step tie. These are finite-sample checks. Neither accounts for unmarked numerical differences.
