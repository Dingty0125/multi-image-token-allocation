# Which features does the reader need after retrieval?

The [document scan](DOCUMENTS.md) uses the 192 highest ranked merger outputs from each page. Can a two-page reader reuse exactly those features? This is a comparison of possible reader inputs after a frozen ranking. It does not benchmark a storage or serving system. Only the averaged question log likelihood and the saliency orders inform retrieval and allocation.

## Reconstruct the decision

Order all physical slots by descending mean question log likelihood. An exact tie goes to the earlier slot. Keep the top two, even if their images coincide, and display them in original document order. Track which slot won separately. Use the same short answer template in every arm, including when one page has no visual keys. Keep all image markers and positions from the joint template. The template supplies no answer, page label, question category, prior grade or likelihood value.

The 3B reader has 384 sites in total. The table lists the winner first, regardless of display order. All four prefixes use fresh key and value states. Only the merger outputs are candidates for reuse.

| Prefix | Winner and runner-up counts | Winner features absent from the scan | Readout levels |
|---|---:|---:|---|
| U | 192 and 192 | 0 | 0, 1, 2, 4, 8, 12, 14, 15, 16 |
| V | 336 and 48 | 144 | 8, 14 |
| X | 336 and 48 | 0 | same nine as U |
| Hard | 384 and 0 | 192 | 16 |

Within each image use the top ranks with lower indices breaking ties. Restore raster order. X has the positions of V. In the list of 144 extra winner sites, destination j takes the winner vector with index floor((2j+1)192/288) from U. Index from zero in raster order within both lists. This moves content to a different position. X requires the extra destination indices. With 16-bit indices those take 288 bytes. Fetching a new 2,048-dimensional BF16 vector means 4,096 logical bytes, so V and Hard have additional payloads of 576 and 768 KiB per winner before any sharing. Re-encoding for verification here has a different cost. Account separately for encoding, the full 192-site scan of every page for every question and the 384-site reader.

Level s assigns the two images total coefficients 24s and 384−24s from the first question token. Divide each total among the surviving keys of its own image. Zero blocks its visual keys throughout the suffix. The image can still influence the prefix. Use the exact [batch and masks](rerun/fetch/fetch_reader.py) with [the position rule](rerun/fetch/fetch_design.py). The stored actions are all U in increasing s, all X in increasing s, V8, V14, Hard16. The four familiar controls are B = U8, M = U14, C = V8 and O = V14. X14 changes the 144 winner features relative to O at matched positions, counts and weights. Hard changes both counts. A historical single-page answer uses a different prompt and provides no matched Hard control.

## Estimate gains and losses

Grade with the [census conventions](CENSUS.md) before averaging all records of the same physical input. The study ANLS keeps an inclusive 0.5 threshold. Results include literal and exact-match sensitivities. The external sample uses the earlier single-page eligibility condition and study scores for lists and None-type entries. Keep all retrieval errors, invalid supplied page indices and the mismatched file. The answer labels are required to score and define the following hindsight maxima.

For input grades b, m, c, o, x and t on B, M, C, O, X14 and Hard, let W be the best U grade, Z the best U or X grade, g = max(0, o−b) and l = max(0, o−Z). The gain credit is the sum of three parts.

* max(0, min(o,W)−b) can be reached using a choice among the nine U levels.
* max(0, min(o,Z)−W) becomes accessible with the additional X levels.
* l remains out of reach in this menu.

Report L and G as the weighted means of l and g. L/G is defined only for positive G. O−Z equals L minus the mean of max(0, Z−o). A menu can outperform O overall and still miss some of O's gains. Its reference-dependent choice cannot be deployed directly.

On each collection the family includes o−b, o−m, o−x, o−t, o−Z and 2l−g. A win over all three fixed reuse rules requires positive simultaneous lower limits on the first three. The last contrast compares unrecovered credit with half of gross gain. Positive and negative signs both require a strict limit, with distances of at most 1e−10 points from zero left open. Constant terms remain descriptive. Reports store fractions, including interval endpoints. Multiply by 100 for points.

The MP sample contains 1,918 inputs in 398 ordered displays. Weight each by the reciprocal of its original component input count before selecting displays. Renormalize once. Draw 396 whole original components with replacement, including 55 inactive. The external sample contains 475 inputs in 121 files with equal file weight divided among each file's inputs. Sample all 119 content groups. The two groups of six effects share a family of 100,000 draws in PCG64 order at seed 261365, first MP, then external. Use the 95,000th ordered maximum absolute standardized deviation from the point estimates with bootstrap sample standard deviations. Repeat at the same seed with 315 and 114 broader groups formed by linking identical questions or rendered pages.

For first-step ties or a true cap, let each flagged call take any grade in [0,1]. Repeat with ties anywhere. Use a single value each time the same call enters a contrast. [The second calculation](analysis/recheck_fetch.py) independently derives memberships, clears rational denominators, sums sampled integers, checks both simultaneous families and optimizes the last contrast using absolute distances. Both calculations use the same grade files and PCG64 generator. Unflagged calls can still change in a different execution.

## Offline checks

Use Python 3.11 or 3.12 with assertions and [NumPy](requirements-analysis.txt) from this directory. The tests check logic and invented scores. They require no model calls.

~~~sh
python verify.py --strict
python -m unittest discover -s tests -p 'test_fetch*.py'
python -m unittest discover -s tests -p 'test_recheck_fetch.py'
python -m unittest discover -s tests -p 'test_reader_jobs.py'
~~~

With both anonymous data files under `data/transfer`, choose a fresh output name.

~~~sh
mkdir -p work
python -m analysis.fetch_application --output work/reader-report.json
python -m analysis.recheck_fetch work/reader-report.json
~~~

The input pair is `physical.json.gz` and `fetch-answers.json.gz`. The second holds one entry per physical input, including both selected indices, winner side, format and tokenized length. Each action has one score row per original record. Its eight fields are study credit, literal credit, generated length, true cap, first tie, any tie, reserved answer and blank answer. The independent check verifies the link to the physical table, all primary estimates and sign decisions, the U and X partition, the 21 levels and both sets of tie bounds. A discrepancy requires investigation before drawing conclusions.

## Measurement history and integrity

An initial shell could not import the original PDF renderer. Restoring its private module path allowed the CPU check to run. The first GPU calibration failed at the original processor's image-container check, before either development display completed. It produced four ungraded ordinary records for the first orientation. We retained the failure and charged 14 seconds. We amended the single-attempt rule once after this failure. The corrected check passes a shallow list of the same images to the stock processor. The ordinary reader is unchanged. The corrected calibration must reproduce the four earlier event digests exactly. No incomplete results or time samples enter any estimate. The amendment is part of the same comparison.

## Optional reconstruction from the original sources

Start in a separate private work area with the exact 3B model, renderer and datasets described in [the scan instructions](DOCUMENTS.md). Complete the scan there, including the two disjoint pilot displays, the admission checks, the 519 evaluation displays and `document_tables --require-identical`. The underlying assets and full scan worker traces are required. Keep the physical table in `work/graded/transfer`. The anonymous summary alone cannot reconstruct the scan activations. These commands never download inputs. Dropping `--run` shows the requested stage without starting it.

~~~sh
python -m rerun.reader_jobs prepare --run
python -m rerun.reader_jobs cpu --run
~~~

This stages six reader files alongside the scan modules without replacing different files. The CPU stage checks the original ranks and corpus, reconstructs every prompt and exercises a small random model. It reproduces the original tuple failure, runs the corrected collector in both image orders and verifies stock IDs, grids and image identities for both winner orientations. It writes both input commitments to `work/list_cpu.log`. The subsequent reader uses the same full-scan rankings and verifies the features of all selected pages. Reserve an idle single GPU and keep the working directory private. Raw outputs include predictions. Each invocation below requests only its named stage.

~~~sh
python -m rerun.reader_jobs dev --run
python -m rerun.reader_jobs decode-dev --run
python -m rerun.fetch_grades work --mode dev
~~~

Inspect the development log and the calibration and forecast fields before deciding on a full run. Both orientations on both displays, full checks on the native rows, a matched math cosine strictly above 0.99, peak allocation below 23,000 decimal MB, complete independent token decoding and the joint 7,200-second budget are required. The corrected process has 886 development seconds. Every reconstruction carries the original 14-second charge into both the 900-second development limit and the full allowance. Exact agreement with the original four event hashes is a rejection check on the recorded configuration. Different hardware or arithmetic may fail this check. The projection uses the measured warmed encodings, medians of three repeated calls, conservative floors and overheads in [forecast](rerun/fetch/fetch_design.py). Each GPU process records its start and stop in integer nanoseconds, with elapsed time charged upward to whole seconds. Use the remaining development-adjusted allowance only if all checks pass. Record failed and incomplete runs without using a partial panel.

~~~sh
python -m rerun.reader_jobs panel --run
python -m rerun.reader_jobs decode-panel --run
python -m rerun.fetch_grades work --mode panel --export work/graded/transfer/fetch-answers.json.gz
~~~

These stages write `listsm3` and `listeval3` in the working directory with separate process and decoding logs. Decoding checks the 452 stored development rows and 50,253 evaluation rows against the tokenizer. Repeated warmup records and split-prefix checks have their own comparisons. Grading reconstructs answers only after checking the raw outputs. To analyze regenerated grades alongside the regenerated physical table, keep the original archive intact.

~~~sh
python - <<'PY'
import json
from pathlib import Path
from analysis.fetch_application import read, examine
result = examine(*read(Path('work/graded/transfer')))
with open('work/regenerated.json', 'x') as f:
    json.dump(result, f, allow_nan=False)
PY
python -m analysis.recheck_fetch work/regenerated.json --data work/graded/transfer
~~~

Exact equality of the original rank and feature commitments is deliberate. A change of model, renderer, batch shape or floating-point execution can invalidate a reconstruction. A new experiment with other choices requires a separate report.
