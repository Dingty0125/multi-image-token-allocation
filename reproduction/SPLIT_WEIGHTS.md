# Removing partner keys and increasing the predicted keys’ weight

A change from 101 to X in the [matched study](MATCHED_S.md) does two things at once. At each suffix query it excludes the partner's visual keys and gives each predicted visual key more weight relative to text. This experiment varies those two operations separately. It was designed after seeing the matched results, on the same panels. All comparisons here use new readings from one complete batch.

## Read the four cells

The frozen Qwen 7B preview uses 48 sites per image and chooses an image without seeing any reference. Keep every decision, including errors. The reader uses the same 252 visual positions on that image and 36 on the partner throughout the four cells. When forming the prefix, all four use nominal sums of 144 per image. From the question onward the table gives the multiplier of each exponentiated visual logit before attention normalization. Text keeps unit weight throughout.

| Rule | Predicted key | Partner key | Predicted sum | Partner sum | Total |
|---|---:|---:|---:|---:|---:|
| 101 | 1 | 1 | 252 | 36 | 288 |
| Mask | 1 | 0 | 252 | 0 | 252 |
| Boost | 8/7 | 1 | 288 | 36 | 324 |
| X | 8/7 | 0 | 288 | 0 | 288 |

The two suffix sums are independent. A zero contributes no attention weight, implemented as a mask. All four rows have 288 positions. Partner information may already have entered a prefix state, and changing a key weight can change later representations. These comparisons identify the effects of the specified operations under this execution. They cannot establish use of particular image content or equal runtime.

## Trace a request

In the order B, Mask, Keep, Hard, 101, X, O, Boost, select columns 4,14,7,16,15,6,8,5 if the first displayed image wins the preview and 4,12,1,10,11,2,0,3 otherwise. These are zero-based indices after undoing the batch permutation. See [the all-sites comparison](HARD_ALLOCATION.md) for B, Keep, Hard and O. All 18 physical predictions are made before scoring. Three repeated rows check consistency and supply no extra votes.

From this directory the following commands use the standard library and anonymous records.

~~~sh
python -BS audit_replacements.py --photos split
python -BS -m analysis.split_weights
python -BS -m unittest discover -s tests -p 'test_split_weights.py'
~~~

With NumPy installed, `python -B -m unittest discover -s tests -p 'test_split_weights_link.py'` also checks drift handling using synthetic records.

The 136 Familiar pairs are calibration data. Each of the remaining 3,132 requests on 557 pairs gets one vote. For total successes, retained O corrections over B, and repairs of errors shared by B and O, evaluate the following five changes.

| Operation | First comparison | Second comparison |
|---|---|---|
| Mask the partner | Mask minus 101 | X minus Boost |
| Upweight the prediction | Boost minus 101 | X minus Mask |
| Interaction | Second minus first in either row | X + 101 − Boost − Mask |

The two paths from 101 to X must give the same net change. The signed interaction can be two or minus two on one request. The five entries of each counts vector give frequencies from minus two through two in order, conditional on observed eligibility. A count of requests with positive contributions therefore need not equal the total positive contribution.

Resample pairs with replacement within Single, Two cues and U, retaining all 157, 226 and 174 pairs respectively, including pairs with zero contributions. Each of the 15 tests uses the smallest symmetric integer radius covering at least 299/300 of its exact empirical mass. The joint empirical coverage is at least 95% by the union bound. This describes resampling the selected panels. Separately vary every capped or tied call over both grades, sharing its value across all four terms and eligibility tests on a request. The reported extremes for a contrast use the joint assignments. A strict direction requires both intervals to exclude zero on the same side. Unresolved signs do not imply equality. All comparisons outside these fifteen are descriptive.

## Reproduce the readings

Use a fresh work directory, the [recorded environment and licensed inputs](RERUN.md), and the same offline assets as the matched run. Inspect the plan. Require the development pair to complete within 600 seconds, headroom of at least 10% of device memory, all 180 split replay checks and minimum whole-prompt cosine above 0.99. Inspect changes of the top token separately.

~~~sh
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs tweval7
python -m rerun.jobs twsm7 --run
python -m rerun.check_split_weights_tokens --work work twsm7
python -m rerun.split_weights twsm7 --work work
~~~

The launcher sets subprocess timeouts of 598 and 7,198 seconds, leaving a two-second allowance within the original 600 and 7,200 seconds. These limits apply to the workers. Setup outside the measured process and the independent CPU checks are separate. A timeout stops the run without marking the job complete. Preserve incomplete outputs separately.

Run the complete batch once, with a 7,200-second worker ceiling. The scorer requires all 693 pairs before attaching references. Save the new output separately. Add `--require-identical` to the scoring command to compare with the archived grades.

~~~sh
python -m rerun.jobs tweval7 --run
python -m rerun.check_split_weights_tokens --work work tweval7
mkdir -p work/comparison/split_weights
python -m rerun.split_weights tweval7 --work work --save work/comparison/split_weights/tweval7.json.gz
python -m analysis.split_weights --data work/comparison
~~~

To inspect cross-run drift, put the previous matched and all-sites raw records and input manifests in the same prior work directory. Then run `python -m rerun.split_weights_link work prior` and compare its output with [the archived counts](data/split_weights/links.json). The all-sites comparison covers 14 shared physical rows and six selected policies. The matched comparison covers twelve rows and five selected policies. Each batch chooses its own preview orientation. Keep first-token, full trajectory, grade, flag, preview and membership comparisons separate. Agreement on a request does not supply an independent observation.
