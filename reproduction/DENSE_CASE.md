# Integer interventions on one selected receipt question

This protocol concerns one retrospectively selected entry, not an independent test population. The pre-existing [nine-choice result](MATCHED_CONTROLS.md) is the starting observation. First use `python -m analysis.split_example` to check the original identity on both readers, all pairs and schedules. There is one entry satisfying the joint criteria. The earlier receipt task assigns a high share to a slot predicted from the question and the images. This entry uses the second slot. The original reference grades are used only for identifying and assessing this particular case.

For the selected 3B input the width K is 96 or 384. Keep the sum of visual-key multipliers fixed at 384, starting with the first question token. The preferred side receives r sites and assigned sum s. Its partner receives K−r sites and 384−s. Within each image the multiplier is its assigned sum divided by its retained count. This leaves indirect access through other prefix states even when an assigned sum is zero.

* At balance use r=K/2, s=192. Sweep every integer s from 0 to 384 on those same sites. Only the endpoints directly suppress one side.
* Keeping the two sums equal, vary the selected count from 1 to K−1. Include joint actions (7K/8,336) and (K/8,48).
* Count balance once, giving 481 and 769 distinct actions. Render fractions on a common grid j=0…384. For sites j=384r/K. This is an integer at both widths. The earlier shares were j in 24,48,96,144,192,240,288,336,360.

## Two executions

Use the original 3B prompts, saliency rankings, retained positions, per-layer offsets, math attention and greedy decoding in [the sweep](RECEIPTS.md) and [the repeat](STRENGTH.md). Replay their own historical outputs before measuring new actions. The original sweep did not retain each generated token or later gaps. The expanded execution retained both. Check the two response identities on the selected eight actions, which need not hold over the entire menu.

Each singleton has a fresh physical prefill. The second layout has nine physical rows and nine suffixes per batch. Pin balance to the first row, add the next eight actions in order and prefill unique masks in first-occurrence order. Fill unused physical rows with balance. All weight-only actions branch from the balanced row. There are 60 and 96 batches, or 1,404 decoded sequences. Verify all repetitions of balance before collapsing them. Keep each row through the batch and truncate its trace at its own first stop. An end token at step 24 counts as a stop.

## Exact reproduction route

Use the pinned [GPU environment and public inputs](RERUN.md). The larger job additionally requires the same historical responses on the selected example, including token equality classes and margins. A mismatch invalidates that calibration. The initial commands assume a separate work folder with source data and all prerequisite indexes. They show the task order. Only commands with `--run` initiate model execution.

~~~sh
python -m rerun.jobs skysm3 skytrain3
python -m rerun.dense_job dev
python -m rerun.dense_job case
python -m unittest discover -s tests -p test_dense_case.py
~~~

For actual model measurements run the historical jobs first. Use `python -m rerun.dense_job dev --run` for the two orientations of the development question. The development and main launches have a 2,400-second aggregate allowance. The 300-second development cap, exact history checks, reverse tests, native cosine above .99 and conservative timing calculation must pass. Charge twice the maximum mean time across developmental orientations and widths for each layout times the number of invocations in the full measurement. Add the greater of 120 seconds and measured setup with overhead, then 60 seconds for verification. If eligible, `python -m rerun.dense_job case --run` measures the selected input. Never use a partial run to draw a conclusion.

`python -m rerun.dense_check dlcase3` verifies the complete outputs and stores the anonymous table in `work/graded/receipts/dense-case.json.gz`. The table preserves equality classes for decoded text and token sequences, lengths, stops, ties, both grades, and which amount was returned. It stores no strings or token IDs. To analyze a newly verified file pass its decompressed JSON to `analysis.dense_case.analyze`. The two new layouts and both earlier histories have distinct keys.

## Reading the comparison

The opposing paths are reweighting at 96 sites and changing sites at 384. Test the full positive integer grids and then include suppression. Report a newly discovered alternative separately from success at an old share. Check that B fails, O succeeds, and the selected single-action winner still succeeds at each width. Loss of the earlier controls or newly successful historical settings changes the interpretation. Grade by the amount parser, the trimmed case-insensitive string and their union separately.

Allow every true cap or zero top-two margin at any recorded step either grade, using one value per distinct action and layout. Require unambiguous preconditions for a forced result. A forced recovery requires a clear success. Forced absence requires each opposing action to be a clear failure. An ambiguous result and disagreement between layouts both remain reportable outcomes. The complete positive grid concerns only those integer interventions. It cannot rule out a non-integer multiplier, a different ranking, timing, question or reader.

## Interrupted executions

Each attempt creates a private sibling file named `dlsm3.progress.jsonl` or `dlcase3.progress.jsonl`. It includes the current batch, completed generations and numerical comparisons. Keep it alongside the private clock and process logs. These records may contain the model's token IDs and predicted strings. They must stay outside the anonymous analysis package. A timeout may leave only a prefix of records. This journal supports inspection only. A failed attempt cannot be resumed, graded or used to infer an effect, even if an answer in the journal is correct.

For the standalone development check, pass the full process duration in seconds, including interpreter startup, to `--seconds`. The charged time is rounded up. Add the difference between charged and in-worker time to setup. The printed `eligible` field compares the projection to all time left. A launch also requires `launchable`, which reserves one additional second for the timeout.
