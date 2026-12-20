# Selected-page answers on complete documents

Use the [complete localization panels](DOCUMENTS.md) with their original physical orders and locked Qwen2.5-VL-3B page choices. A request receives a fresh answer from one selected image with the 384 highest saliencies among 768 visual positions. Break ties by local index, restore raster order and keep the original three-axis positions of all retained tokens. The prompt uses the stripped original question followed on a new line by “Answer the question using a single word or phrase.” The reader never receives the donor's question, an index, or a hint. Greedy generation stops at EOS or 32 tokens.

The comparison varies who supplied the selected page under the same visual compression. It cannot isolate the gain from compression, evaluate a full context model, or establish a speedup. It requires the prior selector over all physical pages. A position in the compressed decoding context still requires encoding the full page. Page labels determine external eligibility as in the earlier study. Neither labels nor answers guide selection.

## Question and cost

For each recipient let C be the grade with its own highest-scoring page, O the mean with the highest-scoring page of each other distinct request on the same ordered display, Z the uniform mean over physical slots and F the first slot. Average grades across repeated records with the same input. For n distinct requests the average with a uniformly chosen first selector serving everyone is Share = (C + (n−1)O)/n. Form this mean within the display before pooling. Averaging all n−1 nonzero cyclic shifts of the decisions gives O. Each such shift preserves the full selection workload, including text. Share requires one selector per display. For m pages, charge 192m visual positions per selector and 384 per answer. F and Z require only the answer. Acquiring alternative grades offline costs extra calls.

**Primary decision.** Using the same reference-string ANLS as the [earlier readers](ARRIVALS.md), evaluate C−Z in each corpus, J = 2O−C−Z on MP and −J externally. Require four strictly positive simultaneous lower limits. Positive J describes retaining more than half the gain only if C exceeds Z. Keep all four coordinates on failure. Also give O−Z, C−O, C−F, O−F, 2O−C−F, Share−F and Share−Z in both collections using a separate multiplier over fourteen terms. Divide pooled C−O by the exact probability that a different supplier changes the page to estimate mean loss on changes. When the probability vanishes this ratio is undefined. The panel contrast includes differences in question style, page count, annotations and source material.

Apply the inclusive half-credit threshold and preserve a score of zero for an empty prediction or the normalized word “none”. Report exact match, literal scoring and literal exact match separately. Each external reference is the stored answer string, including any list formatting and the seven “Not answerable” strings. This common string metric differs from the [benchmark's extraction and type-aware scoring](https://arxiv.org/html/2407.01523v1#S4.SS1). A file with a bad page reference can still receive valid answer credit. Recipient-only sensitivities keep the original supplier pool and renormalize surviving question weights. Check removal of seven None recipients, restriction to 393 scalar recipients, removal of the five invalid page references or their four entire files, all registered file flags, the mismatched key and MP repeated-page components.

## Fixed probability design

Use the [single frozen sample](data/transfer/answer-draw.json), SHA-256 `58ff9029f5d9f790e6f2c339d478d14408757ff3e93ab385743956c85749fb9d`. It was drawn before the full selection results using independent Fisher–Yates permutations with rejection sampling for bounded integers. Each recipient has one donor order excluding self and one separate physical page order. All indices are zero-based. Do not resample on replay.

1. Start with own and first in S. In full supplier mode add all predicted slots. Evaluate O using the actual multiplicity of each predicted slot among the n−1 other requests.
2. In limited mode account exactly for donors covered by own and first. Among the remaining indices, use the first in the donor permutation and assign its page the entire remaining probability. Add that page to S. If none remain this step contributes zero.
3. For Z give every page in S mass 1/m. When r = m−|S| is positive, select the first uncovered slot in the page permutation and give it mass r/m. Keep identically rendered physical slots separate. Decode each scheduled question-slot combination once.

The first eligible element of a uniform permutation is uniform over the eligible indices. Hence the donor estimate is unbiased in limited mode. The page estimate is unbiased conditional on S in both modes. C and F are exact in either mode. Validation of the randomized branch does not require the model or any observed outcome.

Use the cluster weights, duplicate-content IDs, broader connectivity check and 10,000 resamples with seed 261318 from the [localization protocol](DOCUMENTS.md), drawing MP clusters first. Carry the realized second stage with each cluster. These are across-cluster intervals. For fixed-table sampling uncertainty separately report two-sided Hoeffding radii for O and Z on both panels. For normalized recipient weights w and random probability masses p the simultaneous 95% radius is sqrt(log(8/.05) Σ(wp)² / 2). Use zero p for exact donor terms and r/m for Z conditional on the entire donor draw. Bound J error by twice the donor radius plus the page radius. The bound uses independence across recipients, with no requirement of independence between O and Z. Additional ranges free all first-step ties or true caps, then any-step ties or true caps, from zero to one after combining every use of each physical answer. These are fixed-draw sensitivity ranges.

## Reproduction

Use the [analysis environment](requirements-analysis.txt) and the [physical workflow](DOCUMENTS.md). The tests include exhaustive expectation and uncertain-grade checks. The analysis command requires both anonymous grade tables. It needs no external judge or network.

~~~sh
python -m unittest discover -s tests -p test_document_answers.py
python -m analysis.document_answers
~~~

To regenerate the tables, first finish both physical stages and follow the [data and model instructions](RERUN.md). These additional commands print a plan unless given `--run`. Keep their private work directory consistent with the earlier stages. After a complete answer panel regenerate the grade table and run the final analysis. It uses the packaged immutable draw even when the work directory contains only regenerated grades.

~~~sh
python -m rerun.answer_jobs dev --work work
python -m rerun.answer_jobs measure --work work
python -m rerun.long_answers work --require-identical
python -m analysis.document_answers --data work/graded/transfer
~~~

Two disjoint single-question pilots compare dense output with standard generation, check physical identities, reverse execution order, and time six and nine generated tokens for MP and external data. Budget the larger of 110% of the median of five timed trials after warmup or 0.23 and 0.31 seconds respectively for each scheduled read. Include all previous rendering times and the larger observed load and input preparation times. To keep admission independent of the random draw, charge earlier encoding times on the union of all predicted pages and first, then the n most expensive remaining pages or all of them if fewer remain. This covers every donor choice plus at most one additional page per recipient. The number of calls is fixed before sampling. In full mode count the union plus one if there are unselected pages. In limited mode count first and own, one more if there is a donor outside that pair, and one more if pages still remain. Keep duplicate indices only once per recipient. Save a second projection on the realized union solely for reconciliation. Add 15% of that sum and 60 seconds. Run full supplier mode if it fits, otherwise limited mode if feasible. A new system may select a different mode. Record that difference before interpreting a comparison. Use at most 240 seconds for pilot GPU execution and 3,360 seconds for main execution, including any retries within each allowance. Incomplete execution yields no panel claim. The fixed-mode sampling bounds make no additional conditional guarantee given that a job fits the elapsed limit. The private recheck also compares each score against the upstream evaluator and an independent literal calculation.
