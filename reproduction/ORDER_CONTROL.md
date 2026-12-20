# When opposite questions have the same selection scores

[RI-Prune](https://arxiv.org/html/2611.06047) combines query relevance, cross-image correspondence and intra-image representativeness before equal-quota selection. Here **R** identifies an equation-based adaptation to the fixed two-receipt canvas, following sections 4 and 5 of the paper. This measurement concerns these prompts and reader settings. It does not reproduce the authors' software or benchmark scores. **S** and **G** denote [saliency and spatial coverage](MIXED.md).

## Selection

1. Start from the 768 joint post-projector embeddings and the uncontextualized embeddings of every user question token, including the answer instruction. Omit chat delimiters and image markers. Use the BF16 values supplied to the reader, cast to FP32 on CPU for scoring.
2. For each visual site, take its highest cosine similarity with a user embedding. In each image, form 16 prototypes by averaging successive groups of 24 raw visual embeddings in their original order. The second term is the highest cosine with a prototype in the other image.
3. Assign each site to its closest prototype by cosine in its own image. For a site with maximum similarity s whose assigned prototype has n members, the third term is max(s, 0) times ln(384/n).
4. Standardize each of the three terms over all 768 locations with population standard deviation plus 0.000001. Add the three standardized terms. Resolve ties by the lower index. Restore the original sequence order and rotary positions after selection.

Use the top 48 or 192 per receipt for RR. Pool uses the top 96 or 384 across both images. A balanced pair XY uses the indicated side's X ranking and the other's Y ranking. The frozen 3B preview chooses that side using only the visible clause and presence scores. Computing RR and Pool alone requires no preview. The letter S entails a separate vision pass. One direct batch contains all nine ordered pairs in **display order**, the two orientations of ordinary 7 to 1 allocation using S or R, and Pool. Also include both 96-site R sole-source reads at the low budget. Sole-source reads at 384 keep every site from one image. Both widths use ordinary unweighted SDPA. Selection costs differ.

## Two question forms

A is the [original receipt question](RECEIPTS.md). W replaces its opening sentence with one of two instructions.

* Use the receipt with "x", not the receipt without "x".
* Use the receipt without "x", not the receipt with "x".

In each case x is one quoted cue from A. Both clauses in a given sentence specify the same target. A deterministic parser recovers the first clause and checks the complement against it. The ordered sentence enters the reader in full. Opposite W questions exchange two token IDs. The score at each visual site is invariant to this swap, because the only term involving text takes a maximum over position-independent token embeddings. A selector using contextual text features need not satisfy this property. A shared mask can still give two correct answers.

Verify actual token identities, position-free lookup, full priority arrays, mask memberships and directions. Check duplicate masks against complete traces, even if one of them is Pool. Use each pair of W questions under the same display and cue as one two-question unit. Opposite predicted slots are required. Retain all errors and equal totals.

## Finite cost of sharing a mask

In a specified menu of displayed actions, let y(j,a) be the score for question j using action a. Compute the free and common optima before any swap by the predicted slot.

    F = max_a y(0,a) + max_a y(1,a)
    U = max_a [y(0,a) + y(1,a)]

For binary grades the gap equals one precisely when both questions are achievable and their successful actions are disjoint. Otherwise it is zero. Each exception to sharing can recover at most one correct answer. For C conflicts in the fixed table and b unrestricted pair exceptions the best total is the sum of U plus min(b,C). The unobserved choices can depend on the references in this calculation. It is a ceiling on this menu.

For the directed rule P and reverse Q, P ≤ F and P + Q ≤ 2U on each pair. The second inequality adds the two possible shared scores for those orientations. The net advantage P−U equals available gains F−U minus missed gains F−P. Compare against the four-action menus from RG, SG and SR, then all nine actions. Increasing the menu can increase both optima and can decrease their difference. A positive conflict rate alone supplies no evidence that a given controller beats the common ceiling.

## Verification and analysis

Use the [rerun guide](RERUN.md) and the [encoding](ENCODING.md) and [mixed](MIXED.md) checks first. Test both readers on one development pair before the main runs. Require exact agreement of stock and manual uncompressed generation for all 16 prompts per reader. Reverse the direct and split batches, compare initial logits, inspect the FP64 score check, and inspect all repeated A traces. The original check required all 48 initial-logit cosines above 0.99 against both a separate three-row read and the combined direct batch.

The original 7B development gate failed for the combined reference. On the first request of display 0, RO1 at width 384 had cosine 0.982832, with the same first token on both paths. The 3B gate passed. A separate 7B development diagnostic retained the original three-row and combined executions. It also evaluated both using mathematical attention, matching the split backend. The minimum first-vector cosines against the split path were 0.997909 and 0.982832 for the ordinary references and 0.993456 and 0.998074 for their math counterparts. Their corresponding counts of first-choice differences were 1, 1, 0 and 1 out of 48. These are first-step checks on the development pair.

After observing these results, we added a distinct development requirement. The 7B replay must reproduce the failed record, all first-vector hashes and 480 pair comparisons, as well as all earlier control checks. Require all 48 cosines above 0.99 for each matched math comparison and ordinary three-row reference. The original combined failure must be reproduced exactly. The math three-row reference must have the same first choices as split. Keep the complete traces for the two new controls and the native paths separately. Only ordinary default combined and original split paths supply comparison results. Numerical agreement of generated answers is not assumed.

The 7B command runs the [amended development control](rerun/programs/ri_dual_run.py). It rebuilds the same first-vector diagnostic when starting from a clean folder. The expected original status on 7B is `registered_default_pass=false`. A separate matched check is required. Both development records are verified before either main run. The development fingerprints are specific to this environment, including numerical decisions and exact source versions. A discrepancy needs investigation.

For A, compare direct and native split versions of RR−SS, RR−GG, SG−RR, O(R)−RR and O(R)−O(S) at each width for both grade rules and readers. The S and G controls come from the earlier mixed experiment. The comparison is descriptive. A common direction requires the same strict sign on both executions. The low fixed-total treatment, the isolated coefficient and site changes, and W have no corresponding common-path claim.

The first plan prints the development dependencies. Inspect the commands and add `--run` to execute. Do the same for the second plan only after the original 3B and separate amended 7B checks pass. The two grading commands process finished outputs. They do not launch GPU inference.

```sh
python -m rerun.jobs rism3 rism7 --work work
python -m rerun.ri rism3 rism7 --work work
python -m rerun.jobs ritrain3 ritrain7 --work work
python -m rerun.ri ritrain3 ritrain7 --work work
python -m analysis.ri --data work/graded --summary
python -m analysis.ri --data work/graded
```

The analysis uses the ri, mixed and encoding folders of previously graded records. To use archived tables omit `--data work/graded`. All main runs preserve both displays, both cues and both polarities for 186 groups. Per reader, the 1,488 requests in each form give 124,992 new generations. Each matched A and W input contributes 30 ordinary A, 21 split A, 30 ordinary W and three extra W controls. The A full and high sole-source controls come from the matching joint execution. Separate regrading checks the saved scores, 17,856 A overlaps with the earlier direct panel and actual decoder records. The two readers use the same 3B direction.

Each confidence family uses 10,000 whole-group resamples and a simultaneous band from the maximum absolute standardized deviation. Also report a sensitivity with 99,999 group sign flips plus the observation and Holm adjustment. Use the same seeds for the separate parsed and literal analyses. Exclude constant columns from decisions. Keep the fixed-total analysis primary. Show point bounds for tied and capped outputs, allowing opposing terms to move adversely even if they share some grades.

| Family | Contrasts across both readers | Bootstrap seed | Sign seed |
|---|---:|---:|---:|
| Ordinary A | 48 | 261257 | 261258 |
| M minus C on R and differences from S and G | 30 | 261259 | 261260 |
| Complementary W | 80 | 261261 | 261262 |

A directed advantage on ordinary reads requires positive simultaneous lower bounds against both shared rankings and the reverse. The A comparisons for SG come from the earlier mixed family. Exceeding a whole common menu requires the corresponding P−U lower bound above zero. These tests use the same groups as the preceding experiments. They do not correct for the full history of exploratory choices or measure runtime.

## Agreement of two unit-weight paths

Run `python -m analysis.ri_agreement` on the released files or append `--data work/graded`. For each reader, grade, and width 96 or 384, report RR minus SS, RR minus GG, SG minus RR, RO minus RR and RO minus SO. These 40 descriptive comparisons use question A and the original prediction, including all misses. RO and SO give the predicted side seven eighths of the physical sites under R and S. All arms here use unit per-key coefficients. Neither M and C nor the low fixed-total schedule has this matching ordinary path.

The direct grade comes from the A run. RR and RO split grades use the matched R bank. SS, GG, SG and SO split grades use the earlier mixed bank on the same requests. Compare each pair of answers in display coordinates including the selected-side permutation. The reported mismatch counts reconcile the edges through the matched ordinary trace in the earlier run. A coupled switch chooses one path per request for both arms. An independent switch chooses separately for both. For the former sum the minimum and maximum of the two signed gaps per request. For the latter subtract the higher right score from the lower left score for the minimum and conversely for the maximum. Free flagged grades before the same calculations for the indicated bounds. Common direction requires strict signs in agreement. The 48 ordinary comparisons keep their own simultaneous family. This sensitivity is descriptive and grants no coverage on unseen implementations.
