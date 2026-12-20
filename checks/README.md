# Reproduction checks

All commands on this page start at the repository root. Use Python 3.11 or 3.12 with assertions enabled.

| Command | What it checks |
| --- | --- |
| `python -B checks/claims.py` | Recomputes the [evidence ledger](main-claims.md) and checks the inline tables against the selected requests and summaries. |
| `python -B checks/estimates.py --list` | Lists the inputs that can be reconstructed from the numerical records. |
| `python -B checks/estimates.py --all` | Recomputes the listed inputs and compares the results with the [recorded estimates](../figures/inputs). |
| `python -BS checks/exhibits.py --inventory` | Lists the evidence used by each separate table fragment. |
| `python -B checks/exhibits.py` | Regenerates 260 table fragments and 10 figures in a temporary directory and compares them with the recorded results. |
| `python -B checks/exhibits.py --output rebuilt` | Also keeps the rendered figures and table fragments in a new directory. |

## What the checks use

- [Table fragments](../figures/tables) preserve the printed cells. The [inline grids](inline) contain the remaining 14 panels used in claim checks. See [the cross-reference](../TABLES.md) for how these relate to the two appendices.
- [Figure inputs](../figures/inputs) contain numerical summaries. [Chart hashes](chart-hashes.json) record the original graphics. Rebuilding the charts checks numerical inputs separately from graphics bytes. Fonts, platforms and packages can change rendering. Add `--strict-art` to require identical files.
- [Paper locations](paper-locations.json) and the [claim ledger](main-claims.md) use the page numbers of the full appendix. [The concise table guide](../TABLES.md#concise-appendix) points to the same results by the shorter numbering.

## Tests

Use a fresh Python environment. Additional dependencies for image, index and data checks are listed in [requirements-regrade.txt](../reproduction/requirements-regrade.txt). The model weights are unnecessary for the offline tests.

~~~sh
python -m pip install -r reproduction/requirements-search.txt -r reproduction/requirements-plots.txt -r reproduction/requirements-regrade.txt
cd reproduction
python -B -m unittest discover -s tests -q
~~~

For help applying the comparisons to another model, see [the paired-score example](../reproduction/SHARED_IMPROVEMENT.md). For a fresh evaluation from the original inputs, see [the inference guide](../reproduction/RERUN.md).
