# Adding keys on one side at a time

Apply the same 3B preview from the [additional receipt panel](RECEIPTS.md) to its 186 image pairs. There are eight requests per pair and two orientations per request. No ground truth is provided to the reader. The first entry in each pair of counts or sums refers to the predicted source. Retain both orientations. Make the choice in the grading code. At fixed source and count, the higher-ranked positions are identical in all arms.

| Policy | Both low | Selected high | Other high | Both high | Assigned sums |
|---|---|---|---|---|---|
| B | 48, 48 | 192, 48 | 48, 192 | 192, 192 | 192, 192 |
| M | 48, 48 | 192, 48 | 48, 192 | 192, 192 | 336, 48 |
| C | 84, 12 | 336, 12 | 84, 48 | 336, 48 | 192, 192 |
| O | 84, 12 | 336, 12 | 84, 48 | 336, 48 | 336, 48 |

Use LL, HL, LH and HH respectively to denote the four physical states. At the two endpoints, the counts sum to 96 and 384 respectively in every row. The other two states use 240 for B and M, and 348 or 132 for C and O. The mixed states are steps along each ladder with different costs. The high O arm has unit multipliers. Low B and O have multiplier four on every key. Only positive counts are considered.

The common 192,48 starting point supports a second comparison. Add 144 keys to either image, keeping the assigned sums fixed. At equal sums the resulting endpoints are C.HH and B.HH. At uneven sums they are O.HH and M.HH. Each difference between the changes equals an earlier endpoint comparison, so this family tests where the starting score lies relative to those two endpoints.

For C and O, A retains the physical HH prefix but prevents question and answer tokens from directly attending to ranks 13 through 48 of the image with 48 keys. Divide each assigned sum by its number of *visible* sites. The visible counts become 336,12. The same suffix call also repeats HH with all sites accessible, saved separately as open. Evaluate the two differences A minus HL and HH minus A. They sum to HH minus HL. The first changes prefix computation while holding suffix-visible indices and assignments fixed. The second restores direct access and redistributes the same sum over the larger set. Earlier mixing in the prefix remains possible.

## Reproduce

```sh
python -m rerun.jobs growsm3 growtrain3
python -m rerun.jobs growsm3 --run
python -m rerun.growth_check growsm3
python -m rerun.jobs growtrain3 --run
python -m rerun.growth growtrain3
python -m analysis.growth growtrain3 --graded work/graded
python -m analysis.growth growtrain3 --json
```

The first command prints the GPU plan and its dependencies. On a prepared machine, run the development block with the second command. The third checks its 24 direct comparisons, 288 single-row replays and both permutations. Review the text, length and grade differences. A first-logit cosine at or below 0.99 requires inspection before launching the full job. The check preserves all original predictions and exits with an error on that condition. The fourth command executes the full run. The final three commands grade it, analyze the local scores and read the tables distributed in `data/growth`. The 7B reader has separate optional jobs ending in 7. It still uses the 3B preview. A job listing alone does not indicate that the experiment was run.

## Statistics

The 32 logical policy and orientation combinations use 28 unique outputs. Equal-weight B at one orientation shares an answer with B at the other orientation with reversed physical counts. Another eight outputs per request cover A and the HH repeat. All results use the forward batch. The repeated endpoints are compared on text, output length and grades. Gap flags identify tied first or later decisions through stopping. The original historical pass kept first margins alone.

Let sL and sH be the selected-source increments HL minus LL and HH minus LH, and rL and rH the corresponding other-source increments LH minus LL and HH minus HL. Report both order averages, their sum and the interaction, giving eight quantities per policy. With D equal to M minus C the same formulas compare their increments on different ladders. D.s minus D.r is a difference of increments with unequal added counts. It has no per-token interpretation. See `analysis.growth.FAMILY` for all 46 tests. Two negative and positive bounds are required together for a loss from the extra 36 keys under C, one negative on the target-grade change and one positive on the rival-match change. Attenuation requires both direct interactions to support the corresponding signs. Opposite effects from equal additions require opposite controlled signs and a supported difference. Score transitions distinguish switches to the competing total from unrelated errors.

Use separate simultaneous families of 46 primary, eight visibility and six equal-addition comparisons per checkpoint and scoring rule. Each family uses 10,000 joint bootstraps of complete receipt pairs. The 95% critical value is the quantile of the maximum absolute deviation scaled by each nonconstant contrast's bootstrap SD. For rival results omit both equal-amount pairs even for literal grades. Recalculate the denominator in each shared draw with multiplicities. The corresponding sign sensitivity uses zero increments on omitted pairs, 99,999 simulated pair flips plus the observed arrangement, and Holm correction. Seeds are 261234 and 261235 for the main family, 261236 and 261237 for visibility and 261238 and 261239 for equal additions. Constant columns are descriptive. Worst-case point ranges cover flagged outputs and alternate historical grades at shared endpoints. They do not bound unseen execution changes or sampling uncertainty.
