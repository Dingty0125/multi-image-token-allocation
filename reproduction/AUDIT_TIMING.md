# Timing the additional controls

To test a sign using the [sequential rule](SAMPLED_AUDIT.md), evaluate two complete settings on one panel. Each uses 186 pairs in a fresh recorded order and eight questions per pair. The questions include both display orders. The route is the earlier 3B prediction. The two nominal totals are both 384. The low physical width is 96, the high width 384. Keep the threshold at 320 for up to eight endpoints. Each reader supplies two endpoints. The draw is shared.

## What is charged

For each display at each width build three physical prefixes. Use the same cache across the four prompts. The balanced and jointly changed rows B, O0 and O1 form one suffix call. M0, M1, C0 and C1 form the next. Zero and one indicate the favored source. The evaluator records all orientations. It uses the preview's one direction for scoring, including all preview mistakes. The two widths require 14 generated sequences per question and 112 per pair. The earlier rate experiments used a wider batch. This test checks the cost of the four extra rows on the shared cache at both widths.

| Clock | Included work |
|---|---|
| Setup | Reader loading, inventory, decoding the canvases, integrity checks and a disjoint warm-up after parsing arguments |
| Features | Visual features, priority scores, prompt metadata, eight initial prompt packs |
| Context | Width plans, prompt packing, physical KV prefix construction and residual host work inside each display |
| Joint | Three-row B/O suffix calls including cache checks, tracing and text decoding |
| Audit | Four-row M/C suffix calls including the same instrumentation |
| Grade | Reading the frozen route, file integrity checks, parsed grading and exact decisions |
| Gap | Residual host work in the measured group |
| Elapsed | End of warm-up to the synchronized decision for a complete pair, including earlier log and output writes |

Read all clocks in seconds in the summary and integer nanoseconds in the per-pair records. The end-of-decision boundary precedes the current record's file write. A restarted run only admits sums of components. The feature and context clocks include host work in addition to device work. Baseline cost is features plus context plus joint. The direction comes from a prior run. Recomputing that direction is outside these clocks.

The reader keeps both widths through the later stopping time. It freezes each earlier decision and finishes the entire panel to verify both signs. Compare the four-row charge through the stop with the all-pair four-row cost and the all-pair baseline. This is cost accounting within one measured schedule. It does not predict the speed of a job that skips some calls or the latency of a user query. Order-sensitive answers can violate the fixed-table premise of the mathematical risk bound. The census permits a direct check for errors on this order.

## Replay

Use the main [rerun guide](RERUN.md) to prepare the input cache and dependencies. For each reader, run the one-pair development checks first. The three-row call at 384 is checked against direct unweighted decoding. A separate three-row native call supplies the corresponding check at 96, where the measured rows have non-unit weights. The full 14-row and seven-row historical batches are checked too. Earlier stock-generation checks remain prerequisites. Development times include extra repetitions and controls.

```sh
python -m rerun.audit_timing atsm3 atsm7 --work work
python -m rerun.audit_timing attrain3 attrain7 --work work
python -m rerun.receipt_rates rktrain3 rktrain7 --work work
python -m rerun.pair_identity rktrain3 rktrain7 --work work
python -m analysis.audit_timing --graded work/graded
```

The verifier checks schedules, prompts, positions, token traces, active counts, prefix equality, clock totals, route, both endpoint grades and each intermediate decision. For comparison with the prior batches, it checks the same 14 answers for string, amount, parsed and literal grade, first-step tie, parse failure, generated length and cap changes. The old raw records lack token IDs. The anonymous tables retain binary changes and ordered outcome flags. They omit images, decoded strings, generated tokens and amounts. The original 49-output measurements remain the basis for inference on the saliency panels.

For the archived instrumented runs, `python -m analysis.audit_timing` reads local anonymous tables and recomputes all grade and timing summaries. Do not expect an independent run to reproduce exact times.
