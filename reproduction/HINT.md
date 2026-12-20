# Does the reader already know which image the preview chose?

A training-free allocator predicts a slot and uses extra sites or larger attention weights there. A balanced reader sees the same two images but may have to work out the slot for itself. One control gives every arm the same explicit prediction while keeping the original selection instruction. It tests sensitivity to this addition. It cannot ensure that the reader follows the word or separate information from all wording effects.

## Read both eight-setting examples

Use `python -BS paired_readout.py` for point estimates from the two distinct photo panels. Append `--json` for the same counts in structured form. The first block of output compares outcomes of 111 with those of 101 on 226 pairs with two cues. The other four rows use 174 different pairs with one cue. The direction always comes from a separate preview-only calculation. The program checks that the selected grades agree between layouts. For the simultaneous limits and fixed-record checks run `python -B -m analysis.hint` in the analysis environment.

## Reproduce the choices

Run `python -BS hint_choices.py` in this directory. A fresh standard-library process receives only pairs of Yes-minus-No logit differences. It selects the larger for presence, the smaller for absence and the first slot on a tie. The parent checks the recorded decisions and separately compares them to the annotated targets. Use `--choices-only` to skip the target check and return the 696 choices. The 348 previews have two uses each. A preview error stays in every reported overall total.

The 174 photo pairs share a base question within the pair. Each supplies one cue, both polarities and both display orders. The 7B reader has 48 preview sites on each image, then retains 288 of 768 visual sites. The two allocation levels are 144:144 and 252:36 toward the prediction. The three bits in [the reading grid](FACTOR.md) index count, prefix weights and user-text plus decoding weights, in that order. Each ordinary grade uses a designated normalized answer.

## Hold the allocation fixed

All four prompts retain the original clause. U is the original, N adds a neutral field, A names the preview's choice, X names the other image. The strings in a prefixed triple differ at one token. A and X share their allocation and differ only in the direction named in the text. X can name the correct image when the preview fails. Every image pair is read with the three literal fields and the unchanged prompt regardless of prediction or annotation. Input and position equality are checked before scoring.

| Word ID | Field before original user text | Allocation direction |
|---|---|---|
| U | No field | Prediction |
| N | Preview choice: unknown. | Prediction |
| A | Preview choice: first. or Preview choice: second. | Prediction |
| X | The other ordinal from the A row | Prediction |

One LF follows each field. The prediction always comes from the preview without the field. The word is visible from its occurrence. The image prefix has already been computed by then.

## Reuse the comparison

```sh
python -BS hint_choices.py --export N > neutral.csv
python -BS hint_choices.py --export A > predicted.csv
python -BS prompt_change.py neutral.csv predicted.csv --exact
```

Use a fresh directory for exports or choose unused filenames. Add `--exchange` to both export commands for the exchanged batch. IDs include the layout so mixing layouts fails. U and X are also available. All IDs are local to this panel.

To compare your own wordings, supply two CSV files with header `group,request,width,000,001,010,011,100,101,110,111`. Each row gives one request with eight scores in [0, 1]. Use one positive integer width, one row per request, matching request and group identifiers, a common grader and the same predicted slot in the two files. Use nonempty text IDs without leading or trailing whitespace. Each request ID must be unique across the entire panel, even across groups. Order may differ. When importing these functions, use `switch_effects.full_file` on the open CSV or `switch_effects.full` on rows to calculate group weights before calling `prompt_change.compare`. Verify prediction, prompt and reader identity upstream. The files are sufficient for the signed descriptive comparison. They cannot recover logits, token alignment or flag uncertainty.

For each wording separately, a gain is an answer that passes under 111 and fails under 000. On those gains compare 011 against 100 (PP) and 001 against 110 (QQ). Let D be QQ minus PP. The reported change in D is the second file's D minus the first's. It equals the within-gain change plus the contribution on arrivals minus the old contribution on departures. Departures already have a minus sign in the output. The opposite pairings QP and PQ use 001 against 100 and 011 against 110. Across all requests the change in advantage is the change in 111 minus the change in 000.

The tool uses exact decimal scores and integrates over a common pass threshold, including for partial grades. It provides both raw sums and points after averaging within group, then equally across groups and multiplying by 100. Never interpret changes of membership as direct mechanisms. The exported files also work with [the three-change tools](FACTOR.md).

## Reproduce the estimates

Run `python -B -m analysis.hint` with the [analysis environment](README.md) for the ten fixed comparisons, 100,000 paired draws, simultaneous limits and separate free-grade ranges in both layouts. The interaction is the difference in D between A and N. Its polarity contrast subtracts the presence interaction from the absence interaction. A different sign of a decision between two wordings does not by itself establish a nonzero interaction. Individual subgroup counts, U and X, changes to the composition of gains, and the historical controls are descriptive.

Run `python -B -m analysis.hint_history` for the separate nine-row comparison with the original selection clause, a stripped question and an ordinal command on the earlier Familiar pairs. The command replaces the clause and tells the reader to ignore one image. This lookup uses only the question-start weighting schedule, even though the historical execution also ran earlier weighting. Its gains and losses are recomputed within each wording.

## Rerun the reader from source images

Use a fresh work directory, the 3090 environment in [RERUN.md](RERUN.md), the pinned photo inputs and the same offline reader. Keep assertions enabled. The numerical export and the CSV examples need none of these assets. For an actual rerun first stage and verify the inputs. Without `--run`, `rerun.jobs` lists dependencies and commands. With `--run`, preparation reads the two metadata indices to build an answer-free manifest. The configuration in `rerun/factor_origin.json` fixes code and device identities. It supplies no earlier predictions.

```sh
python -m rerun.inputs list photos 7b
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs hteval7
python -m rerun.jobs htsm7 --run
python -m rerun.check_hint_tokens --work work htsm7
python -m rerun.hint htsm7 --work work
```

In the worker specification and the printed `rerun.hint` report, `requests` counts continuations across wordings before the two batch layouts. The ungraded development pair has four base requests and 16 continuations. The evaluation has 696 base requests and 2,784 continuations. Each layout runs 18 physical rows per continuation. Development also uses auxiliary and forced checks. The paper and `analysis.hint` use the 696 base requests as their full denominator.

Check the ungraded development pair first, including 324 whole-versus-split checks, independent decoding of 648 ordinary and auxiliary traces plus 72 forced 24-step paths, exchanged batches, position equality and resources. Inspect any failure before proceeding. The general rerun commands do not reserve GPU time or manage a paid instance. Keep the raw logs and generated text private.

```sh
python -m rerun.jobs hteval7 --run
python -m rerun.check_hint_tokens --work work hteval7
python -m rerun.hint hteval7 --work work --require-identical
```

Use `--save scores/hint/hteval7.json.gz` instead of `--require-identical` to store a separate result. Compare any changed outputs before interpreting a rerun. For the new result use `--root scores` in the analysis or `--data scores` in the CSV export. The scorer attaches references after both layouts are complete. Historical command counts use a separate archive and a different intervention.
