# Answering the same question on every physical page

The [earlier sample design](DOCUMENT_ANSWERS.md) exceeded its time allowance at the development gate. Its two candidate schedules never ran on the evaluation questions. This follow-up was designed after seeing [localization](DOCUMENTS.md). It uses the measured page choices, the same 3B reader and one fresh answer for every combination of recipient and physical page. Its only use of the earlier sample is to check the original pilot and time projection.

## What is compared

Let \(h_i\) be the page selected for question \(i\), using question likelihood on each page at 192 of 768 locations. Keep the earliest physical page on a top tie. Four such ties occur on MP. For each of the \(n\) distinct questions in the display, evaluate the masked reader on all \(m\) pages at 384 locations per call. Rank by visual saliency and then by local index. Restore image order and the original coordinates before reading. Each answer sees one page and the recipient's own question in the original short-answer prompt. Decode greedily for at most 32 steps, including any terminal token. There is no page hint or donor text. The page label is used for panel construction and later evaluation. Selection and answer generation never consult it.

Let \(a_{ip}\) be the mean credit over reference records with that same input when recipient \(i\) reads slot \(p\). The same measured grade can enter multiple comparisons.

| Policy | Grade for recipient i | Selection cost |
|---|---|---|
| Own C | \(a_{i,h_i}\) | One selector |
| Another O | \(\sum_{j\ne i} a_{i,h_j}/(n-1)\) | One selector |
| Uniform Z | \(\sum_p a_{ip}/m\) | Zero |
| First F | \(a_{i,1}\) with one-based slots | Zero |
| Share | \((C+(n-1)O)/n\) within this display | One selector per display |

In O each supplier counts even if several choose the same page. A uniform nonzero cyclic shift of decisions implements these marginal averages while preserving each question's selection cost once. Share uses a uniform first question for the entire display. Each policy reads one page per answer. A selector costs \(192m\) reader-input visual positions plus its text, with all pages still encoded. Per-answer accounts also report the answering text, 384 visual positions and the decoded length. The cost of building the table itself is separate. It covers 519 displays, 9,846 page encodings and 42,672 calls, including 144 repeated rendered-page and encoded-question combinations. Repeated physical slots keep their own weights. The 42,865 grade records include repeated references. No timing ratio follows from the token counts.

## Interpretation and uncertainty

Use the [same answer metrics](DOCUMENT_ANSWERS.md) including the default inclusive half-credit ANLS, exact match, literal ANLS and literal exact match. MMLongBench-Doc uses stored strings here, including list formatting and seven “Not answerable” strings. This differs from its [official scoring](https://arxiv.org/html/2407.01523v1#S4.SS1). Track the five recipients with invalid nominal page labels in the main analysis. The release-specific checks remove these recipients or their files, conflicting metadata or repeated content. Separately omit the seven non-answer types or use the 393 scalar answers. Filters preserve the original suppliers, then renormalize the remaining recipient weights. The [localization guide](DOCUMENTS.md) defines panel selection, physical slots, connectivity and weights. Page indices in the stored data start at zero.

Write \(J=2O-C-Z\). The majority interpretation requires \(C>Z\). The planned joint pattern requires positive simultaneous lower limits for C−Z on MP and external, J on MP and −J externally. A separate descriptive family contains O−Z, C−O, C−F, O−F, 2O−C−F, Share−F and Share−Z on each panel. The last two quantify the value of paying for a single selected page instead of choosing a page without looking at a question. Conditional loss on a changed page divides the pooled C−O by the weighted probability of a change. If this probability is zero the ratio is undefined.

Resample all 396 MP components (341 active) and 119 external clusters with replacement, renormalizing their weights in each draw. External weights represent 121 files. Repeat with 315 and 114 broader clusters. In each scope, restart PCG64 at 261318, draw MP first and use 10,000 replicates. For each family, center at the measured scores, divide by bootstrap sample standard deviations and take the maximum absolute deviation. The two-sided multiplier is its inverse empirical 95th percentile. A degenerate family gives no positive joint decision. These intervals describe cluster variability under this design. They do not account for choosing the extension after localization. Both donor and uniform means integrate the recorded cells exactly.

For fixed-table sensitivity, allow each physical ANLS score with a first-step tie or a true cap to range over [0,1]. Repeat for any-step ties or true caps. Combine all coefficients of that cell within the contrast before varying it. EOS on the final step is distinct from reaching the cap without EOS. Allowing separate changes to repeated inputs can widen these ranges. No decoder behavior is inferred from the hypothetical regradings.

## Replay

Run from the [analysis environment](README.md). The unit tests work without newly generated records. The analysis requires both the physical selection and complete answer tables.

~~~sh
python -m unittest discover -s tests -p test_census.py
python -m analysis.census
~~~

For fresh inference, finish the [physical workflow](DOCUMENTS.md) and run the [earlier pilot](DOCUMENT_ANSWERS.md) on the same private working directory. Do not run either earlier evaluation schedule. Follow the [model and input setup](RERUN.md). The first two commands below print their plan. Add `--run` to execute each one. The pilot checks 28 pages against the dense native reader and reverse replay, including five old pilot cells. The projection uses the larger observed setup and reader costs plus a 25% margin and 120 seconds. The time limits of 240 seconds for the pilot and 21,000 seconds for the full panel include worker startup. Both jobs must finish with a closing timestamp and status zero. A failed gate or an interrupted panel yields no partial comparison. The estimated time remaining in the worker log extrapolates by display count. It will tend to overstate the remainder as the run shifts to shorter displays. Keep the earlier regenerated physical table under `work/graded/transfer` alongside the census table.

~~~sh
python -m rerun.census_jobs dev --work work
python -m rerun.census_jobs measure --work work
python -m rerun.census_records work --require-identical
python -m analysis.census --data work/graded/transfer
~~~
