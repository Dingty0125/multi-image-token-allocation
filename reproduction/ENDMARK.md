# Sensitivity to one terminal period

This retrospective check changes only grading in the [question pairing and exchange study](ARRIVALS.md). The very small reader returned a period at the end of many answers. A period can close a sentence or belong to an abbreviation. Ignoring the last one can conflate distinct answers. The primary ANLS and exact scores continue to use the archived predictions without this change.

Lowercase the string, strip surrounding whitespace, remove one final ASCII period if present and strip surrounding whitespace again. Apply this rule to both predictions and accepted answers. Drop any references made blank, assigning zero if no acceptable reference remains. Empty predictions and the reserved word `none` receive zero under the default convention. This rule can change a prediction's reserved status. Use the same inclusive threshold of 0.5 for normalized edit similarity and the same exact-match indicator.

## Reconstruct the comparison

From this directory run the following commands with NumPy installed.

```sh
python -m analysis.endmark double --out two-pages.json
python -m analysis.endmark triple --out three-pages.json
python -m analysis.endmark window --out four-questions.json
```

The [analysis](analysis/endmark.py) binds the alternative grades to the unmodified table of questions, choices and responses by its digest. All models, physical actions, reference records and both orders where applicable remain in the check. Each repeated input retains one physical answer per action. Several grades may attach to it. Reference counts include both display orders. Physical counts in the original two-page archive include the full balanced expansion study, including some widths unused in the exchange contrasts.

The `old` and `changed` fields contain the original and rescored estimates. Use `default.score` for ANLS, `default.exact` for exact agreement and `levels` for average scores in each reader and allocation setting. The 60 fixed pairing comparisons, 48 exchange comparisons per original panel and 42 allocation comparisons on three pages keep their respective original sampling units and resampling draws. Confidence intervals are simultaneous within a family for one convention and metric. A change in which intervals exclude zero does not test the difference between scoring rules.

## Regrade the archived model responses

After generating the ordinary arrival records from raw model outputs, including their dependencies, run the following commands on that same work directory.

```sh
python -m rerun.endmark double --work work
python -m rerun.endmark triple --work work
python -m rerun.endmark window --work work
```

The [extractor](rerun/endmark.py) checks the original record identities, repeated inputs, references and scores before deriving the alternative credits. It saves no answer strings in the anonymous tables. Repeat the numerical commands with `--data work/graded` and new output names.

## Evaluator conventions

For the archived runs we checked the default ANLS and exact grades against the upstream string evaluator. The period variant applies the explicit rule above. The page-choice diagnostic uses a separate weighted calculation. A record earns one exactly when the chosen index equals its designated index. We also compared both preview choices with the pinned binary retrieval method on all 2,132 displayed reference records across the three panels. All 4,264 binary checks agree. Average duplicate records within a distinct displayed question first, then use the component and eligibility weights in the original analysis. Epoch selection in the upstream training code has no role in fixed-checkpoint inference.
