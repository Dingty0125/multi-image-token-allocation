# Which parts of a page decision need to be shared?

This experiment distinguishes using a compressed page twice from applying one page choice twice. It uses the same Qwen2.5-VL-3B model and the same visual sites for both tasks. It follows the [arrival analysis](ARRIVALS.md) and [session controls](SESSIONS.md). These are subsequent comparisons on the same validation documents. They do not supply a new independent test population.

## The two caches

W precomputes the 384 highest ranked positions per page together in a single 768-position visual prefix, in display order. A processes those exact positions in two independent single-image prompts. It preserves the retained feature bytes and the spatial coordinates within each page. Retaining both compressed pages makes it possible to change the selected page at the next question. No question has to be known when building the cache. The second page in W has a different rotary offset and can attend to the first page. Extracting its K/V vectors from the joint prefix would give a different computation.

Each independent prefix consists of 15 leading positions, 384 sites and an image terminator at rotary coordinate 47. All three axes of the suffix start at 48. The 36 decoder layers store 36,864 bytes of keys and values for each position. A keeps 29,491,200 K/V bytes and 48 coordinate bytes. W keeps 28,975,104 K/V bytes and 24 coordinate bytes. Visual K/V alone is 28,311,552 bytes in both cases. This describes persistent state between questions. Temporary tensors, cache copies and the work of encoding two full images contribute additional costs.

For each question, fork both parents. Append the existing 23-position instruction and assistant suffix followed by the stripped question. For n question tokens, take the last n+1 logits and use the first n of those rows. This includes the instruction logit predicting the first token. Compute the mean of n target log probabilities after conversion to FP32. Charge every input, including the last row whose prediction is unused. Start a clean answer fork from the higher scoring page. Break ties in favor of the first displayed page. Use the same answer instruction and the same 32-token generation cap on each possible action. No selector state or question history enters the answer. Every eligible answer is scored even when its page choice misses the labelled page.

On constructed displays the original cached W answers come from the session trial. On original page pairs the new W reads are matched to the unbroken balanced calls by input, sites and positions. Each of 1,783 inputs has two isolated reads, two separate scoring suffixes and an unbroken scoring reference. The 831 original input combinations each have a new W read. This gives 4,397 new answer calls and 4,406 credits. The extra calls used for numerical and counterfactual checks are excluded from a policy's charge.

## Policies and inference

* A, W and Z read the current choice, the joint cache and a uniformly chosen isolated page respectively. F takes the unbroken 384-site scores and D the earlier 192-site scores, then both use A's isolated answers. D incurs 1,536 visual positions when run with two old previews and the full bank.
* Hb and Mb share the page selected by the first question. H pairs requests from the same original source and M averages the two mixed matchings. A fair first arrival supplies the page choice for the two requests. S and X borrow a slot from a same-source or opposite-source partner. They satisfy Hb = (A + S)/2 and Mb = (A + X)/2 as identities of the weights on the observed answer calls.
* O borrows a slot from a uniform different question on the same ordered display. Ub averages the first and second request, giving (A + O)/2. The 18 singleton galleries contribute to the execution checks only. Original display masses are fractions of distinct inputs in their connected components. Keep these fractions when conditioning on two or more requests. This leaves 160 contributing components out of 173, 166 displays and 813 distinct inputs.
* LH and LM run one old 384-site preview, cache only the selected 384-position single page and reuse it. Hc, Mc and Sc are the hard cached Shared and New Short alternatives in the session comparison. AH and AM are the two Reserve workloads. The soft variants have a 7 to 1 quota. W, A, L, the bank with a frozen choice, cached Shared and New Short incur 768 visual positions per two-question session. Text work and transient memory differ.
* J = 2O − A − Z. Require positive simultaneous lower limits for A − Z and J to claim majority retention of A's increment over Z. The two signed predictions on constructed displays are Hb − Mb and A − Mb, both positive. A recommendation on the constructed task requires positive A − W and A − Sc. An extension over W to originals requires its own positive A − W. Superior performance to a frozen first route on original sessions requires positive A − Ub.

Use one simultaneous family of 18 differences per grading convention. The primary outcome is default ANLS. Draw 10,000 whole-unit bootstrap samples, first 119 constructed pairs then 173 original components per replicate panel, from one PCG64 stream seeded 261321. For each panel divide resampled totals by resampled eligible masses. Use the 9,500th sorted maximum absolute centered deviation standardized by bootstrap sample standard deviation. Retain comparisons of standard deviation at most 1e−12 in the inventory without a directional decision. Combine coefficients on each physical answer before freeing caps and first-step ties, then any-step ties. Separately allow either slot on tied routing calls. All these sensitivities concern point estimates.

## Reproduction

Use the standard [offline setup](RERUN.md). Inspect development rank and endpoint changes before the full run. The isolated task depends on the previously measured session and balanced jobs. The online policies see only pixels, their retained features and each current question. Selector and reader files from earlier jobs are consulted only after physical execution for each group.

~~~bash
python -m rerun.jobs bksm3
python -m rerun.page_bank bksm3
python -m rerun.jobs bkeval3
python -m rerun.page_bank bkeval3
python -m analysis.bank_results
~~~

The job commands print a dependency plan by default. Actual measurement requires the `--run` option of the [runner](rerun/jobs.py). Use the grade builders for the preceding jobs first. For a newly rebuilt archive supply the analysis command with `--data work/graded`. The CPU audit verifies every original component in the lexical key order used by the historical credits, while preserving the physical file and display order. The development timing comparison uses two orders and two passes per method on 21 held-out documents with a fixed four-token decode. Recording includes cache construction, prompt processing, saliency, both selection branches, both reads and incremental decoding. Peak allocation is measured relative to the synchronized baseline. Session observations are aggregated within document first. Quality and timing use disjoint images.

## Sensitivity to repeated wording

As an additional check, connect any original resampling units containing an identical question string, including links between the two panels. Keep the 119 constructed pairs first, followed by the 173 original components in anonymous group order, including the zero-mass components. The 18 shared question strings contribute to 12 components spanning both panels. Resample the resulting 239 connected groups in common, 10,000 times with the original seed. Preserve the two distinct denominators, the 18 simultaneous contrasts and the weight of each original observation. The point estimates stay fixed.

In the primary score, 17 of 18 signed or unresolved decisions persist. Only the original two-page shared-choice comparison Ub minus W changes, from [−7.91, −0.18] to [−8.13, +0.04] points. The linked interval includes zero. Using A instead of Ub on those documents yields +2.27 points, with linked limits [0.87, 3.66]. Exact wording is one possible source of dependence. The original analysis uses independent panel samples.

~~~sh
python -m analysis.bank_links > by-wording.json
~~~

With the private development and inference records available, run `python -m rerun.bank_links work` to regenerate and verify the anonymous group memberships.

## Simulation precision

Run `python -m analysis.bank_precision` as a post hoc precision check on the exact-wording sensitivity. Hold the observations, 239 linked groups, weighting, 18-column calibration and original score definition fixed. Repeat the 10,000-draw calculation at seeds 261321 through 261340. Also examine 1,000,000 draws at seeds 261321, 261322 and 261323. These repeat bootstrap computations estimate simulation variability on the same observations. In particular inspect the upper endpoint for Ub minus W and the lower endpoint for A minus Ub on the original two-page panel. The registered draws and the separate sensitivity remain as originally defined.

