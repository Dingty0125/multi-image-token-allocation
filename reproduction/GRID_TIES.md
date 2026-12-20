# Spatial coverage under tied distances

The 24 by 16 grid has four central sites. G starts with the first of these sites in row-major order. At every step choose an unselected site maximizing its shortest Euclidean distance to a selected site. Break ties by the smallest row, then column. H prefers the largest column, V prefers the largest row, and X prefers both larger indices. They apply these changes at every tie, including the first site.

Reflecting the order G across the column axis, row axis or both generates the three alternatives. This follows by induction. Each reflection preserves distance to the center and maps the selected and remaining sets bijectively. The list of distances to the selected points is identical for corresponding candidates. Only the ordering of tied candidates changes. The reflected traversal therefore obeys the same maximization at every prefix. Its coverage radius and all matched pairwise distances also agree. Image pixels, the coordinate frame and the reader stay fixed. The masks contain different visual keys in their original causal order with their original rotary coordinates. Content and position can both change.

## Reproduction

Use the [joint features](ENCODING.md) and the [mixed study](MIXED.md) with the same ordered 186 pairs. The [setup](RERUN.md) gives the execution switch. Run both development jobs and check their outputs before the full evaluation. Once the parent jobs are present the following commands print the two plans and grade their outputs locally.

```sh
python -m rerun.jobs grsm3 grsm7
python -m rerun.grid_ties grsm3 grsm7 --work work
python -m rerun.jobs grtrain3 grtrain7
python -m rerun.grid_ties grtrain3 grtrain7 --work work
python -m analysis.grid_ties --data work/graded
python -m unittest discover -s tests -p test_grid_ties.py
```

Inspect the directional disagreements in either grade after regenerating the two grade archives. For bundled data replace `Path('work/graded/grid')` by `Path('data/grid')`. Display rows and the predicted direction have separate counts. GG compares the same spatial control in the earlier mixed experiment against its current replay.

```sh
python - <<'PY'
from pathlib import Path
from analysis.grid_ties import KEYS, read, summary
import json
for key in KEYS:
    report = summary(read(Path('work/graded/grid') / (key + '.json.gz')))
    for grade in ('score', 'exact'):
        for name in ('native_disagreement', 'earlier_GG'):
            print(key, grade, name, json.dumps(report[grade][name], indent=2))
PY
```

For a fresh run, first grade the receipt, geometric, encoding and mixed parents as described in their guides. Omitting `--data` selects local bundled grades where available. The experimental script reads no annotation boxes. An optional offline program uses total-value word rectangles for a descriptive overlap check. It requires the verified CORD-v2 training Parquet files, matching Pillow image dimensions, CORD index and two completed receipt panel runs. Execute the following from this repository.

```sh
export ARIS_WORK="$PWD/rerun"
(cd work && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B "$ARIS_WORK/programs/grid_overlap.py")
```

Area is measured by adding the portion of each axis-aligned word rectangle in retained cells and dividing by the sum of rectangle areas on that image. The mean weights each usable receipt equally. Common pixels in two rectangles count once per rectangle. The script explicitly reports missing values, fallback to the whole annotated line, clipping and empty records. It verifies both orientations against each saved top list. It prints only aggregate data and whole-input digests. Overlap after padding cannot establish whether a contextual feature encodes a word.

## Estimands

The ordinary comparison uses the two balanced B and predicted 7 to 1 O allocations at both widths. In joint batches of twelve, each of the four traversals contributes a balanced row and two skewed orientations. The split comparison runs B, M, C and O with each traversal. It uses fixed total 384 and native total K for low width 96 and a common total for width 384. Only the saved prediction chooses a direction at scoring time. There are 24 ordinary rows and 84 split rows per request. Both grades report direct-only, split-only, both correct and neither correct for the matched native calls.

For an outcome f, Vt averages the two row reflections, Hz averages the two column reflections, I subtracts the two single reflections from X plus G, and P compares V to G. The ordinary family has 48 comparisons over B and O, three width statistics (low, high, change), four contrasts and two readers. The split family applies the same four contrasts to D = M minus C, along with four D values and one comparison of saliency to the mean spatial D. Its five statistics include low and change at both totals, plus high. Both readers give 90 comparisons. Each group of eight requests contributes one observation. Retain all detector errors. Use the original predictions and two scoring rules separately. Raw occurrence counts in the source report and direct report use a common numerator in quarter units, so `net_num / (4 * 1488)` is the reported estimate as a fraction. Lower and upper counts allow arbitrary grading of each tied or capped answer in the adverse direction.

The 95% simultaneous bands use maximum standardized bootstrap deviations within each family and grade, from 10,000 draws of intact receipt pairs. Seeds 261266 and 261268 apply to the ordinary and split comparisons. Sign flips are a separate sensitivity under sign symmetry, with the next seed, 99,999 random flips plus the observed assignment and Holm adjustment. Constant columns remain descriptive. To compare changes use a contrast of changes, never the presence of a significant result in just one condition. This study was proposed after seeing separate-image measurements and the inclusion pattern of G.
