# Which Change Recovered the Answer?

**Matched Controls for Multi-Image Token Allocation**

When a vision-language model corrects an error after moving more visual tokens to one image, could it have made the same correction by changing how it reads the tokens it already had?

**[Extended Technical Report (PDF, 184 pages)](docs/extended-technical-report.pdf)** · The appendix guide on page 11 leads to the measurement protocol, reproduction steps and all 262 supplementary tables.

[Tables and figures by paper number](TABLES.md) · [All results by topic](reproduction/RESULTS.md) · [Reproduction guide](reproduction/README.md) · [Model runs](reproduction/RERUN.md)

## Compare corrections on the same requests

The ordinary allocation keeps seven sites on the predicted image for every one on its partner. *Hard* moves the full budget to the predicted image. *Mask* keeps the ordinary cache and blocks access to the partner's visual keys from the question onward.

| Evaluation | What Hard gains over the ordinary allocation | How much Mask also recovers |
| --- | ---: | ---: |
| [Paired photos](reproduction/results/photo-controls.md#ordinary-levels) | 389 corrections | 322 of 389 (82.78%) |
| [Two-page MP-DocVQA](reproduction/results/document-controls.md#decomposed-levels) | 4.916 ANLS points | 0.340 points (6.92%) |

These are gross gains before losses. Photo requests contribute one vote each. Document scores average within components first. The percentages use unrounded values. The panels differ in inputs, budgets, previews and grading, so the gap alone cannot identify a cause.

On photos, two ways of setting the same image odds each correct 340 errors but lose 70 and 178 correct answers, respectively. See the [strength comparison](reproduction/results/strength.md#dose-levels) for the interventions and [paired tests](reproduction/results/strength.md#dose-tests) for uncertainty.

## Reproduce Tables 1 and 2 on CPU

From the repository root, use Python 3.11 or 3.12 with assertions enabled. These commands need only the standard library and the numerical records in this repository.

~~~sh
cd reproduction
python -BS verify.py --strict
python -BS cache_comparison.py
python -BS shared_improvement.py
python -BS start_here.py
~~~

The first command verifies the records and program inventory. The next two recalculate the two tables. The last reconstructs the opening example and the effects of changing when the controls start.

## Explore the evidence

| Question | Results | How to reproduce |
| --- | --- | --- |
| Does the mask recover the same errors as a rebuild? | [Controls](reproduction/results/overview.md#cache-actions) | [Paired scoring](reproduction/SHARED_IMPROVEMENT.md) |
| How much can a different weight recover? | [Photo weights](reproduction/results/strength.md) · [Page weights](reproduction/results/overlap.md#quota-levels) | [Matched strength](reproduction/MATCHED_DOSE.md) · [Page controls](reproduction/PAGE_DECOMPOSITION.md) |
| Does the first weighted query change the outcome? | [Paired starts](reproduction/results/starts.md) · [Query roles](reproduction/results/queries.md) | [Start comparison](reproduction/PHOTO_MATCH.md) |
| What changes when the budget grows? | [Budgets](reproduction/results/widths.md) · [Linked corrections](reproduction/results/switches.md) | [Movement](reproduction/MOVEMENT.md) |
| When do additional visual features help? | [Copies](reproduction/results/features.md) · [Retrieval](reproduction/results/retrieval.md) | [Feature controls](reproduction/HISTORIES.md) |

The [experiment index](reproduction/RESULTS.md) covers all 272 numbered tables in the technical report, including two additional panels. The [table guide](TABLES.md) also maps every table in the concise appendix to the relevant rows. The [evidence ledger](checks/main-claims.md) links reported values to records and calculations.

## Run the broader checks

In a fresh virtual environment, run these commands from the repository root. Figure generation uses Matplotlib. The extended numerical checks also use NumPy and SciPy.

~~~sh
python -m pip install -r reproduction/requirements-search.txt -r reproduction/requirements-plots.txt
python -B checks/claims.py
python -B checks/estimates.py
python -B checks/exhibits.py --output rebuilt
~~~

Use a new directory for `--output`. This writes the rebuilt figures and table fragments there. For a list of table sources, use `python -BS checks/exhibits.py --inventory`. To recompute every supported set of estimates, run `python -B checks/estimates.py --all`. See the [checks guide](checks/README.md) for the test suite and file layout.

## Data and scope

The repository contains numerical readings, aggregate statistics, analysis code, plot inputs and inference programs. For a fresh model run, follow [the environment and data guide](reproduction/RERUN.md). It identifies the original sources and evaluation protocol. Obtain the model checkpoints and source datasets separately under their respective terms. The source images, original question and answer text, raw model responses and LaTeX manuscript sources are excluded.
