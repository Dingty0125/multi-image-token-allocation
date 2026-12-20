# Receipt feature replacement

## Intervention

The model sees one original question on two receipts. The preview is the same 3B estimate used in the [replication](RECEIPTS.md). We study how sensitive a generated amount is to the source of the 48 visual vectors on the lower-count receipt. These vectors are contextual outputs of the vision encoder and merger. A feature can carry information from beyond its nominal grid cell.

Two original pairs form a block. In each direction the two receipts in one pair are the potential donors for the other pair's smaller allocation. Ordering by image checksum determines both the blocks and the two donor identities. The selector has no access to the amounts or the donor information. Replacements use the candidate features and their ranks alone. The reader never receives another pair's question, answer, coordinates or box annotations. This is a diagnostic on artificial inputs. A deployment would have to acquire and encode the other images.

For each displayed query use the same 336 and 48 locations and original decoder positions. Leave the 336 intact. On the 48 side, keep the unaltered assignment or introduce features from donor A or B at ranks 1–12, 13–48, or both. Use the corresponding rank band within the donor. Match the two sets in ascending grid order, within each band. The combined transfer is the union of the two disjoint transfers. All 48 sites were available in the wider C and O readings. Only the first 12 were present on that side at low retention. Under C the nominal share is equal across images and the per-key factors are 4/7 and 4. Under O each key has factor one. Compute a new prefix after any feature change, then use exactly that prefix for both coefficient assignments. The 48-site source can be the requested receipt on a preview miss. No example is discarded for this reason.

## Outcomes and checks

The two presentations, four prompts, two pairs, two orientations, seven variants and two policies produce 448 suffix decodes per block. A full reader evaluation uses 93 blocks. Keep the forward batch for reporting, irrespective of numerical comparisons. The reciprocal development smoke checks all 448 suffix orders, 224 direct ordinary predictions and 112 comparisons each for prefix-row permutation and singleton decoding. Record answer and grade drift, including later logit ties and exact gaps. The study compares 5,952 no-transfer strings with the original C and O runs. Audit timing covers the whole block including vision, all reader variants, transfer checks and logging preparation. Report the peak allocation and each bank's tensor payload separately. No per-stage deployment time follows from that total.

Run the following commands from the code root. The job command prints its plan. To execute with local data and a GPU, use the same name with `--run` once the input indexes have been built. A corresponding 7B run requires `pcdev7`, `pcdev3`, `rktrain7` and the original 3B signal from `rktrain3`. Reconstruct the earlier receipt grades first for either reader. The names in the job registry also cover optional runs.

```sh
python -m rerun.jobs dnsm3 dntrain3
python -m rerun.receipt_rates rktrain3
python -m rerun.donors dntrain3
python -c "from analysis.donors import read, report, Path; print(report(read(Path('work/graded/donors/dntrain3.json.gz')))['score']['signs'])"
```

The regrading commands write the local run to `work/graded/receipts` and `work/graded/donors`. The separate command `python -m analysis.donors dntrain3` reads the supplied table in `data/donors`. Use `--require-identical` on a regrading command to compare with that table when available. Do not overwrite the reference copy.

Each record stores the agreement with four possible reference values in four bits. In increasing order of bit value they are the requested receipt (1), the other original receipt (2), donor A (4) and donor B (8). Multiple matches can coexist. The first 14 columns give results when the first slot is favored, the next 14 when the second is favored. Within either set use the exact order in `analysis.donors.COLUMNS`. Indicator arrays for the generation cap, a first tie, any tie and an invalid amount are separate. The ID `pair` indexes the previous receipt table. The resampling unit here is the larger `block`.

Set h to the match to B minus the match to A. If the two donors have the same total, h is identically zero. Tracking is half of h with B inserted minus half of h with A inserted. It measures how much more often the output matches the donor that supplied the inserted features than the alternative donor. The test for the added sites requires simultaneous support for positive tracking under C and a positive excess of that tracking over O on ranks 13–48. Both conditions are assessed within the twelve-comparison family. The output of `--json` includes exact transition counts, matched literal scores, block counts, leave-one-block-out estimates and sensitivity to orientation and flags. For the descriptive subgroup with both original answers correct, eligibility is fixed by parsed grades on the two same-batch original outputs, four distinct parsed totals, an affirmative cue and correct preview. Its literal analyses use the same rows. The paired sign flips are a symmetry check. Relabeling the two donors would also change the sign convention and leave tracking invariant.
