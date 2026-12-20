# When do visual weights begin on the original document questions?

The test compares two starting times with all four answers linked on each record. It uses the previously studied two-page MP-DocVQA validation subset. The number of sites, the two assigned sums, the predicted page and the original order are held fixed between starts. Only the two crossed controls have non-unit multipliers in the main comparison. The historical question-only grid is used to measure discrepancies across executions.

## Check the matched controls without installing libraries

Run from the reproduction directory with Python 3.11 or 3.12. These examples use the standard library, decode the frozen preview scores and integrate each threshold interval using rational arithmetic on the recorded decimal grades. The JSON values are fractions of the entire panel. Multiply by 100 for points. Rows of `weighted` are P and columns are Q, ordered as in `order`. The two `H` fields use that same order. Only the binary version includes a second matrix of raw record counts.

```sh
python onset_example.py --pages 7B
python onset_example.py --pages Smol --exact
```

Omit `--exact` for study ANLS. To inspect or replace the inputs, export the two grade tables to fresh files. The last command uses the same interface as the [photo example](ONSET.md). It checks that each reference record keeps its width, group, B grade and O grade. These tests alone do not verify that an implementation kept its prompts, positions or answer strings identical.

```sh
mkdir -p work
python onset_example.py --pages 7B --export P > work/document-p.csv
python onset_example.py --pages 7B --export Q > work/document-q.csv
python onset_example.py work/document-p.csv work/document-q.csv
```

## Recompute the results on CPU

Run from the reproduction directory with the analysis dependencies in the [main guide](README.md). No model files, questions or answers are needed.

```sh
python -m unittest discover -s tests -p 'test_page_onset*.py'
python -m analysis.page_onset
```

The result is a JSON object. The keys under `panels` are `poeval7` for Qwen2.5-VL-7B-Instruct and `poevals` for SmolVLM2-2.2B-Instruct. The columns of `score` are study ANLS. The columns of `exact` are binary string matches. Both use lowercase and strip exterior whitespace. Empty predictions and the reserved answer `none` get zero. A similarity of 0.5 counts. The ANLS denominator in a comparison is the longer normalized string length. The best reference match receives credit.

Each file in `data/page_onset/` is a gzipped object with `name`, `groups` and an ordered `examples` list. Its rows join the historical grid on group, display and iteration. Group numbers order the component keys. The fields `input_group`, `slot` and `annotated` give the physical request, preview prediction and evaluation annotation. The code recomputes all slots from `data/preview.json.gz` alone. A frozen 3B reader scores question likelihood on 192 sites per page. The larger mean log probability wins, breaking a tie toward the first page. All 126 disagreements with the annotated page remain. The answer generator does not use these annotations. Each orientation is available before the choice.

Within each row the 18 entries of `cap`, `first`, `tie`, `length`, `score` and `exact` follow the same order. Positions 0 through 8 apply the intervention at the first visible visual key (P). Positions 9 through 17 wait until the first prompt query (Q). Within either half, first-page counts index rows, first-page sums index columns. Both range over 48, 192 and 336 with complements to 384. With zero-based indices the main comparisons use the following entries.

| Predicted page | B | O | M at P | C at P | M at Q | C at Q | Opposite O |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 4 | 8 | 5 | 7 | 14 | 16 | 0 |
| Second | 4 | 0 | 3 | 1 | 12 | 10 | 8 |

The three diagonals at positions 0, 4 and 8 have duplicate entries in the second half. Positions and markers follow the uncompressed reader. The intervention adds log of assigned sum divided by the final site count to every allowed visual key on that page. This applies even when only some of the keys are visible. Both starts use the same bias from the question through decoding. Qwen retains 384 of 1,536 possible sites under its saliency order. Smol retains 384 of 810 under the five-tile spatial order. The two configurations also differ in architecture, rendering and visual resolution. The comparison does not estimate which of those differences matters.

## Interpret a row or a table

A record with baseline grade b and joint grade o earns gain mass equal to max(0, o − b). Within (b, o] the two controls pass each threshold up to their own grade. Each entry of the four-by-four table is a length. Its lower endpoint is the largest of b and the grades that must fail. Its upper endpoint is the smallest of o and the grades that must pass. Empty intervals contribute zero. P indexes rows and Q columns, ordered neither, C alone, M alone, both.

* `raw` sums lengths. `points` averages first within each component, then equally across the 173 components and scales by 100. Among 834 reference records, three pairs share their input but have conflicting page annotations. The 831 physical inputs span 184 ordered displays. The primary calculation grades a shared output separately against each record's references. `repeated.merged` instead averages the arm grades before forming intervals. `repeated.unique` omits all six records. Each sensitivity recomputes weights within surviving components.
* `P` and `Q` weight the corresponding axis by 0, −1, +1, 0. Positive values favor weights alone. A forward switch moves from C alone to M alone. Its contribution to `delta` is twice its mass. Subtract the reverse contribution to obtain `direct`. The remaining `residual` equals `both_net` plus `neither_net`. Transitions from neither to both and back enter movement and contribute zero signed change. `per_gain` divides a signed contribution by gain mass and multiplies by 100. It is undefined at zero mass.
* `outside.full` uses all thresholds. `outside.other` subtracts the matched gains, including other thresholds on the same records in the remainder. `stricter` raises b to at least the grade from the opposite joint split. Both calculations retain the primary denominator. These comparisons are descriptive.
* `historical` measures gains and H separately on the earlier Q grid. Signed drift is new Q minus old Q. The nine bits per field of `changed` compare exact output text, active length, cap, first-step gap, first-step tie and the two grades, where a one means disagreement. The counts in `drift` include all 834 reference records. A changed gap need not change the answer. The earlier run does not provide all later-step margins.

A stop at decision 32 is a stop. `cap` means exhaustion without a stop. `first` marks a tie at the first decision and `tie` marks at least one tie up to and including the stop or cap. The two flag definitions take their unions with caps. In `flags`, `all` counts 18 emitted rows per input. `core` counts the two shared anchors once each and the four single controls. Call counts deduplicate physical inputs. Rows count reference records. The `clear` comparison omits affected records and recomputes weights within remaining components. The main estimates keep every record.

The flag ranges under each grade vary the six distinct readings and recompute eligibility. A reused anchor takes the same value at both starts. For exact matching enumerate the two bits. For ANLS each fixed ordering makes a matrix entry linear, and the closed regions meet at ties where the entry is continuous. Every vertex of such an ordering region sets the free coordinates to fixed local grades or to zero or one. Enumerating these values therefore attains each marginal endpoint in the relaxed problem. The same string need not realize every completion. In particular, repeated inputs with different references are relaxed separately. These are outer bounds on fixed-panel sensitivity.

The twelve simultaneous intervals use 100,000 identical PCG64 index draws with seed 261400. Each draw resamples 173 whole components with replacement. Divide the absolute centered deviations by the bootstrap standard deviations with divisor 99,999. The 95,000th ordered maximum supplies the multiplier. Constant columns receive no calibrated interval. Interpret a change by its difference interval, and a reversal by opposite level intervals that both exclude zero. Assess each reader and grade separately. The intervals omit selection of these previously studied inputs and numerical variation across executions.

## Reconstruct the 18 readings with model weights

Use the local environment, public data access terms, asset placement and model versions in [RERUN.md](RERUN.md). The first command below only prints the schedule. The second verifies cached assets. Following the environment setup, building the index and running the development checks exposes no study scores.

```sh
python -m rerun.jobs mppsm3 posms posm7 mppeval3 mppevals mppeval7 poevals poeval7
python -m rerun.inputs verify pages 3b 7b smol2
python -m rerun.inputs index pages
python -m rerun.page_provenance
python -m rerun.jobs mppsm3 posms --run
python -m rerun.page_onset_check posms --work work
python -m rerun.jobs posm7 --run
python -m rerun.page_onset_check posm7 --work work
python -m rerun.page_onset_decode posms posm7 --work work
```

The original paired experiment ran one job at a time on one RTX 3090. Each development job used one excluded display with the actual question and a second prompt at least as long as the longest evaluation suffix. Independent split replay, a fresh prefix and reversed rows check positions, masks, first logits, active token IDs and top-two gaps. The independent one-pass shape has a separate cosine floor above 0.99. A stronger test adds cosine above 0.999 and first-choice agreement. The observed 36 rows per reader all passed that check. The extra 32-step stress run ignores stops and is excluded from all study grades.

The portable runner verifies both development records before either new evaluation. It does not reproduce private operating limits or administer rental time. The paired study allocated at most 900 seconds per calibration, measured from launch to return, and admitted both readers together. A reader's projection in seconds was the ceiling of 180 + 1.25 × (setup + 184 × prefix preparation + 831 × stress). Require peak allocated and reserved memory below 90% of the device and at least 10% free at measured boundaries. The two projections plus actual rounded calibration walls had to fit 12,000 seconds, leaving 2,400 seconds for verification. The disk check required more than the larger of 3 GiB and 1 GiB plus 6 × 831 times the two combined development archive member sizes. These checks describe the original resource decision. The time spent on counterfactual answers does not predict deployment latency.

Once these checks pass, the three historical main runs supply the frozen choice and baseline Q grids. Independent regrading also checks agreement of these earlier records with the bundled directions, grades and reference mappings. A changed environment can fail this comparison. Report a discrepancy instead of substituting archived outputs for mismatched answers.

```sh
python -m rerun.jobs mppeval3 mppevals mppeval7 --run
python -m rerun.jobs poevals --run
python -m rerun.page_onset_check poevals --work work --save work/poevals.json.gz
python -m rerun.jobs poeval7 --run
python -m rerun.page_onset_check poeval7 --work work --save work/poeval7.json.gz
python -m rerun.page_onset_decode poevals poeval7 --work work
```

Add `--require-identical` to a check of an evaluation to compare the entire reconstructed numerical export with its counterpart in `data/page_onset`. The separate CPU decode uses the matching local tokenizer and generation configuration, excluding the stress path. The original readings and question text stay in your work directory. To analyze your two exports together, keep the earlier reference grids, make an isolated copy and supply the copy as an argument.

```sh
mkdir -p work/paired/grids work/paired/page_onset
cp data/preview.json.gz work/paired/
cp data/grids/mppevals.json.gz data/grids/mppeval7.json.gz work/paired/grids/
cp work/poevals.json.gz work/poeval7.json.gz work/paired/page_onset/
python -m analysis.page_onset --data work/paired
```

A different hardware or numerical path can change answers. This comparison describes one matched execution. It does not establish invariance across environments, model families or new questions.

## Verify the numerical preview

From a prepared work directory containing the 3B likelihood job, the following check compares each pair of means to the two archived numbers. It aligns every request before averaging over question tokens with high-precision summation. A changed score can leave the same winner. The output distinguishes any change to the pair of means, any change to the selected page and a possible disagreement between the recomputed mean ordering and the original device ranking. The original 834 pairs matched exactly and the largest difference from the worker's lower-precision means was below 0.000001.

```sh
python -m rerun.page_onset_preview --work work
```

Use `--require-identical` to require exact agreement with the archived pairs and all decisions. Numerical drift on a fresh run can legitimately make that check fail. The measured P and Q comparisons both use the frozen scores.

## A post hoc check of final punctuation

The main comparison uses the unmodified scoring rules above. SmolVLM2 had 260 improvements by ANLS but only five by exact agreement. Among the 260, the reallocated answer ended in an ASCII period on 259 records. On 139 records that failed exact matching, deleting that period and trimming the exposed end on the prediction alone would match an existing reference.

To check sensitivity, lowercase and trim each prediction and every reference. Remove at most one final ASCII period from each and then trim the exposed end. No other punctuation changes. Repeat both grades on the transformed strings, still giving empty and reserved predictions zero credit. Recompute gains and contrasts on every record. This is a different scoring rule motivated by observed results. A terminal period can be meaningful. The extra comparison is descriptive and does not enter the sampling family.

```sh
python -m analysis.page_period
python -m unittest discover -s tests -p 'test_page_period.py'
```

The anonymous file `data/page_period.json.gz` retains the row keys and all 18 decisions per record for both readers. The numerical fields are indicators of a terminal period and previously missed exact matches recovered by changing the prediction alone, plus ANLS and exact scores after changing both sides. To generate the file from two complete private reading jobs, use

```sh
python -m rerun.page_period --work work --save work/paired/page_period.json.gz
python -m analysis.page_period --data work/paired
```

Use the paired data directory prepared above. The regrading step checks each original outcome first. Add `--require-identical` to the first command when checking equality to the included grades. In this panel SmolVLM2 has 144 exact gains after symmetric trimming. Of the 139 additional matches in the prediction-only check, 138 now count as gains. One has an exact baseline as well. The original five still count and one new gain is outside the original ANLS gain set.
