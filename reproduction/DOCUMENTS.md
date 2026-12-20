# Full-document question localization

This follow-up uses a frozen page selector across two document collections. For each current question it scores **every page** in the supplied order, without a retrieved shortlist. It does not generate answers. It uses no page label at inference. Labels determine eligibility in the external collection and provide credit after inference.

## Data and scores

* The MP-DocVQA sample uses the 4–20 page validation galleries from the [label study](TRANSFER.md), including records used earlier in development. Divide each of 396 component weights among its distinct inputs, retaining singleton galleries in that denominator. Condition once on two or more distinct questions on the same ordered display. There are 341 active components, 398 displays and 1,918 inputs. For conflicting records on one input average their slot credits. A supplied page index starts at zero.
* The external sample uses the [original pinned Hugging Face table](rerun/external_pages.json) for MMLongBench-Doc. Group identical question strings within a file. Keep one identifier per question after deduplicating each list and requiring unanimous nonempty single-page records. Each of 121 files with at least two such questions receives equal weight shared among its questions. There are 475 inputs. Use physical one-based page positions including front matter and blanks. This convention need not coincide with a printed page number. Five of the 475 references have no matching slot. Invalid questions remain in the denominator and give every slot zero, including in the uniform mean.

On each 32 × 24 grid the last full vision attention layer supplies a query-independent selection of 192 merged positions by decreasing received attention, breaking ties by local index. The program restores raster order and scores the stripped question tokens with the [same 3B prompt](rerun/programs/mp_design.py). The page with the highest mean log probability wins, with earlier positions winning ties. It charges 192 visual appearances per page per question plus separate text. The encoder runs once per page of a display. The total charge therefore grows with page count. A comparison in which each question instead receives the choice of another question on its display can average all cyclic shifts exactly. Each shift preserves aggregate scoring cost.

Write C for mean own credit, O for mean credit using a uniformly selected different question's slot and Z for the mean under a uniform physical slot. When C exceeds Z, positive J = 2O − C − Z means that O retains more than half of the advantage over Z. The joint directional comparison comprises C − Z in each collection, J on MP and −J externally. Each coordinate must have a strictly positive lower limit. Report fixed first-page credit, O minus that control, plurality over the other questions (earliest tie), coverage, lengths and costs separately. These are diagnostic. A fixed first-page policy can by itself produce positive J.

For interpretation the code also evaluates agreement on a valid page between independent reference draws on different questions. Subtract cases of valid agreement missed by the supplier. Add cases where the supplier missed its own reference but hit the recipient's. This gives O, even if some references cannot match any slot. The [sharp bounds](TRANSFER.md) are recomputed on physical actions allowing all-zero credit vectors. A positive observed margin need not be forced by the observed localization floor.

## Uncertainty and data quality

Use 10,000 resamples of intact MP components and, independently, 119 external content clusters. Sample as many clusters as in the source with replacement and renormalize each replicate. File weights within a duplicated external cluster travel together. A single NumPy PCG64 stream with seed 261318 draws MP indices, then external indices. The 95th percentile by inverse empirical CDF of the maximum absolute centered deviation divided by each coordinate's bootstrap sample standard deviation sets a common multiplier for two-sided limits. Degenerate variation voids the joint decision. A separate sensitivity joins units sharing an encoded question or a rendered page even if it is constant. This cannot test independence under all sources of correlation.

The [physical input program](rerun/programs/document_source.py) checks a manual against both the authors' GitHub blob and a Hub SHA-256. Two student-guide keys contain the same PDF. The original [GitHub documents](https://github.com/mayubo2333/MMLongBench-Doc/tree/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/data/documents) contain a second identical pair. The file listed as an emissions presentation contains a digital-measurement presentation. The distributed bytes agree with the GitHub blob and Hub SHA-256 despite a contradictory size in one pointer. Credit for this key only measures nominal index matches. Retain both names for the prespecified point estimate and omit the mismatched file separately. See the [issue report](https://github.com/mayubo2333/MMLongBench-Doc/issues/13) and [later corrections](https://github.com/VectifyAI/MMLongBench-Doc-V2/tree/3aba3c6831a432ee882f763435f9ebe92ab75ed9/data/corrections). Separate checks remove flagged files, drop files with invalid labels, use zero-based positions or pool byte-identical contents before drawing another question. MP checks use equal display weights or omit components with any repeated original page bytes. None chooses the offset by performance.

## Recompute

From the code root install [the analysis packages](requirements-analysis.txt). The [tests](tests/test_physical.py) require no model outputs.

~~~sh
python -m unittest discover -s tests -p test_physical.py
python -m analysis.document_reuse
~~~

The analysis reads `data/transfer/physical.json.gz`. Each row contains anonymous grouping indices for files, repeated image bytes after rendering and exact token sequences, physical labels, score vectors and token counts. The raw per-token traces, images, file paths and question strings remain outside this table.

### New inference

Prepare pages, the 3B model and the verified `aoweval3` parent following [the reader instructions](RERUN.md) and [the arrival controls](ARRIVALS.md). Use a fresh private work directory. The additional PDF step was checked on Linux x86-64 with the wheel pinned in [the PDF requirements](requirements-render.txt). Run the following in order. Removing `--run` previews an individual stage. Only the explicit fetch step below downloads additional public documents. The acquisition program checks the mirror against the recorded release and falls back to the authors' repository for the manual.

~~~sh
python -m pip install --require-hashes --no-deps --only-binary=:all: -r requirements-render.txt
python -m rerun.document_jobs fetch --run
python -m rerun.document_jobs inventory --run
python -m rerun.document_jobs dev --run
~~~

The GPU stages first compare the prepared input digest to the registered CPU inventory and reconstruct the original page labels. The development check uses two singleton documents excluded from the sample. It compares the masked prefix to the native processor, reruns calls in reverse batch order and checks both true singleton and reversed page batches. Inspect any changed ranking before scaling. The time estimate charges the observed staging time per page including rendering, the largest measured median for each batch size and a factor of 1.2. The paired main workload must fit 5,760 projected seconds. Setup, preflight and recovery share an additional 1,440 seconds. The 7,200-second research limit includes previous GPU attempts and any recovery. The program timeouts apply to one attempt each. The calculation uses the original hardware environment. Other machines need separate budgeting.

### Numerical checks on the two excluded questions

The initial requirement of identical full rankings **failed** on the 19-page development document. With one page per call, positions 17 and 18 changed order. Reversing the pages also interchanged positions 11 and 12 when the final batch changed membership. Scores here are restored to physical page identities before comparison. Neither change affected the first five positions. All nine MP pages retained their ranks. The independent check at unchanged batch sizes preserved every rank on both documents. The strict original check remains available with `python -m rerun.document_scores work lfsm3`. It raises an assertion on the original archive.

After observing these discrepancies, we required a separate exact reconstruction. For each page measure its own score in batches of one through four copies. Also test two mixed schedules covering every row of every width. Require every token value and score to agree exactly at a given width, including all native and reversed records. Require the same ranking under high-accuracy summation. All 816 archived token values and both lists of alternate scores were recovered. The full program uses every original page, four per call, with an unpadded final batch. The two development inputs provide no bound on unseen changes. The amendment only permits the recorded pattern of changes subject to the additional checks. Replays with no changes may still use the original rule. Each measurement, grade and dependent answer stage rechecks eligibility.

~~~sh
python -m rerun.document_jobs shape --run
python -m rerun.document_admission work
~~~

The three timeouts cover 360, 150 and 6,500 seconds, respectively. Check the original and amended status before the main measurement.

~~~sh
python -m rerun.document_jobs measure --run
python -m rerun.document_scores work lfeval3
python -m rerun.document_tables work --require-identical
python -m analysis.document_reuse --data work/graded/transfer
~~~

The grade builder rechecks [the earlier anonymous labels](data/transfer/annotations.json.gz) and every recorded token likelihood, visual ranking and slot choice. The final equality flag compares the new table value by value with the provided scores. For a deliberate platform change, omit that flag and document differences.

## Scores around the first five boundaries

To summarize all adjacent gaps used by the ranking comparisons run `python -m analysis.page_gaps --data work/graded/transfer`. Sort distinct input scores in descending order, favoring lower page indices when equal. A gap is the retained score minus the next excluded score. The two tail quantiles take ordered observations at ranks ceil(0.05 n) and ceil(0.95 n). For even n the median averages the central two. Each distinct input has equal weight. For k at least as large as the number of pages, count the input only in the no-boundary total. The file distinguishes a final batch of fewer than four pages and whether it includes one of the two boundary positions. These are descriptive diagnostics of the recorded scores. A large or small gap by itself gives no numerical guarantee if the execution changes.
