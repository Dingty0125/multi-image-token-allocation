# Reuse across a two-question session

This experiment uses Qwen2.5-VL-3B for both preview and reading. It keeps the same [119 page pairs and four requests](ARRIVALS.md). A session is two questions in sequence on one ordered pair of pages. H and M denote the prescribed partners, grouped by original source or averaged over the two mixed matchings. The first arrival is uniform within each pair. Each question is answered in a new conversation. Only question-independent prefixes, features and a page choice may transfer. An answer, its tokens or its correctness never determine the next mask.

## Budget

A visual position is charged each time the language decoder processes a newly supplied visual embedding. A copied key or value remains live in attention. The charge excludes cache copies, attention to stored states, selector and template text, vision work and generation. See the separate timing records for their combined cost under a fixed-length test.

| Policy | First question | Second question | Total newly processed visual positions |
|---|---|---|---:|
| Shared | 384 preview, 384 read | Same page choice, 384 read | 1,152 |
| Balanced | 576 read | 576 read | 1,152 |
| Short | 192 preview, 384 read | 192 preview, 384 read | 1,152 |
| Cached Shared | 384 preview, retain 384 reader positions | Read from the shared prefix | 768 |
| Wide | Retain 384 per page | Read from the same prefix | 768 |
| New Short | Store two 96-position preview prefixes, read 288 | Score the new text, read 288 | 768 |
| Reserve | Store the same preview prefixes, retain 384 reader positions | Score the new text. On disagreement read 192 using its choice, otherwise reuse the first read | 576 or 768 |

The orientation menu gives all visual positions to the preferred page or assigns them in a 7 to 1 ratio. A discarded page keeps its template markers. The larger cached comparator processes two sets of 384, each containing half the original 768 sites per page. Prefix reuse ends immediately before the question. The scorer stores the final prefix logits to predict the first token and then reads the submitted question. All layers are copied into separate mutable storage for each suffix. The development checks rebuild the parents and reverse the prompt order.

Let p denote the probability that both questions' short choices agree. Reserve spends 768−192p in expectation. New Short uses fresh answers. Reusing a matching answer prefix there could save a further 288p appearances. The measured New Short scores describe the fresh reader implementation. The resulting numerical changes under a further cache split have not been measured.

## What to compare

The grade table contains 13 actions per request, with five stored prefixes and eight fresh reads. It enumerates the outcomes of possible independent sessions. None of the measured policies builds the whole table at inference. Archive the long, short and split short decisions, including mistakes. For Short and Reserve under the new budget use the actual split short score. S_old is a diagnostic with the fresh short choice on the new 288 results. The suffix and preview may differ from unbroken calls numerically, even for identical inputs.

Write Hc and Mc for the shared cached scores, H0 and M0 for the original Shared, B0 for Balanced, W0 for a fresh 768 read, Wc for Wide and Sc for New Short. For either workload T,

    (Tc − Wc) − (T0 − B0) = (Tc − T0) − (Wc − W0) − (W0 − B0).

The first two terms on the right use identical masks across executions. The last is the width difference under a fresh prefill. Require simultaneous support for the two opposite signs and their paired change to describe a ranking switch between regimes. Report conservative bounds for the fresh gap and width difference by combining the existing joint limits. A bound using a column with standard deviation at most 1e−12 is descriptive. A partner reversal within the cached regime requires positive Hc−Mc, positive Hc minus the specified rival and negative Mc minus the same rival in the same menu, all supported simultaneously. Reserve can change with the partners and has a separate resource ceiling.

The [signed policies](analysis/session_policy.py) enumerate two arrival orders within each pair. For a pair i,j let G be a question's cached 384 grade under its own short decision and F its fresh 192 grade under that same decision. With D indicating disagreement, its two-order Reserve score per question is

    (G_i + G_j)/2 + D (F_i + F_j − G_i − G_j)/4.

The first term averages to the same value under H and M. The code also computes a shared short-choice baseline that keeps the first choice at 384 for both questions and a replay with archived short choices.

There are 17 contrasts per menu and one common Wc−W0. Average the two displays of each page pair, then resample 119 pairs with replacement 10,000 times, seed 261289. Use a separate 95% maximum absolute standardized interval family for each metric and convention. Default ANLS is primary. Combine coefficients on each physical execution before freeing grades on ties or truncations, and keep fresh and cached executions distinct. The 35-column family is separate from the earlier 60 comparisons.

## Reproduction

With NumPy installed, use an empty output location. Results are fractions. The anonymous input files omit question text, generated strings, weights and page identifiers.

~~~sh
python -m unittest discover -s tests -p 'test_session*.py'
python -m analysis.session_results > sessions.json
python -m analysis.session_cost > timing.json
~~~

For fresh inference, first complete the [paired selector and 3B reader](ARRIVALS.md), including their development dependencies, in the same private directory. Preview each job command before using its `--run` flag. Check the four-question development report, the scorer controls and both stock and split changes before continuing. Run the single timing check before the full sessions.

~~~sh
python -m rerun.jobs cssm3
python -m rerun.sessions cssm3
python -m rerun.jobs ctsm3
python -m rerun.session_profile ctsm3
python -m rerun.jobs cseval3 ctdev3
python -m rerun.sessions cseval3
python -m rerun.session_profile ctdev3
python -m analysis.session_results --data work/graded > rebuilt-sessions.json
python -m analysis.session_cost --data work/graded > rebuilt-timing.json
~~~

Timing starts from two resized CPU images. The 21 development documents have two distinct questions on their original page sequences. Use their first two pages even if evidence is elsewhere. Every session includes vision, saliency, routing, text setup, physical packing, copying and two four-token greedy decodes, continuing through any stop. Four emissions require three incremental forwards after the first prediction. Exclude startup, warmup, file access, resizing and text decoding. Include the implementation's input checks, saliency hook, template fingerprints and synchronized stage boundaries. Average two orders and two passes per method within a document before taking distributions and paired differences. The time summary distinguishes selector template positions from conditional question positions. Each processed question on each page includes a final token whose next-token prediction is unused. The final input position is still charged. The peak per session is the largest observed allocation after that session begins. The timing audit also reports the maximum of these peaks. Memory in the timing summaries uses decimal MB. The between-request live allocation includes tensors outside the logical retained payload. Neither peak allocated memory nor the logical payload measures total device reservation. Timing and accuracy use disjoint images.

## Additional checks

In development the one-token routing probe ran once per display for alignment. The original reverse checks covered the eight ordinary selectors and 104 reads. A later control inserted the one-token probe first, then last on a new parent, and checked all five requests in both directions. The four parent records and all 20 scores, including the token-level arrays, matched the development archive. This extra probe never enters an answer or latency comparison.

The offline analysis below links page pairs that share identical question wording, then takes the transitive closure. The 476 original questions have 465 distinct wordings. The 119 page pairs form 108 groups. Bootstrap each group as a unit and divide by the number of sampled pairs, including repeats. Retain the separate 35-contrast families, seed, and equal weight per pair. This retrospective sensitivity leaves both New Short reversals intact.

~~~sh
python -m analysis.session_links > sessions-by-wording.json
~~~

For the additional GPU check, first complete cssm3 and aoweval3. From the reproduction directory use the same private work folder. Save a new control record and verify it against the earlier records and the anonymous wording classes. Keep assertions enabled.

~~~sh
python - <<'PY'
from rerun.inputs import environment, prepare
import subprocess, sys
subprocess.run([sys.executable, '-B', 'session_single.py', '--cache', 'cache/snapshots',
                '--out', 'session-single.json'], cwd=prepare('work'),
               env=environment(), timeout=180, check=True)
PY
python -m rerun.session_probe work
~~~
