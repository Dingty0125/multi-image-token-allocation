# Reporting which isolated change recovered a gain

This diagnostic uses the [four receipt readings](RECOVERY.md) on the same 1,488 requests in 186 image pairs. It is a retrospective check of the information retained by a score summary. All bounds concern logical arrangements of observed binary grades. They make no prediction about rerunning a specific model. They have no sampling interpretation.

## Recommended record

Keep a common request ID for all four answers and the cluster ID, route, width, nominal totals, ranking and execution. For B (balanced), M (weight change), C (site change) and O (both), retain correctness, termination and numerical flags. When only counts can be released, the rows B,O and columns M,C in the four-by-four success table give the full single-setting diagnostic. Per-cluster copies allow resampling. For switches across widths the records must also stay aligned across widths.

For the particular question of **how a wrong B becomes a correct O**, report four integers per desired group. Let G count B=0, O=1. Among those G cases let X count M successes, Y count C successes and H count their intersection. The exclusive counts are X−H and Y−H. Both succeed H times and both fail G−X−Y+H times. The net X−Y needs only one signed count in addition to the gain size. Each case may involve other changes in contextual states and competition for attention. These successes do not assign causal credit.

For a graded score between zero and one the identities can also be used at any *common* threshold. Integrating threshold counts preserves gain mass. A single binary cutoff need not represent a continuous score. The empirical bounds here use binary amounts and exact strings only.

## Which summaries suffice?

Use B,O to define four strata in order 00,01,10,11. Preserve these two grades on every request. Allocate M,C grade combinations arbitrarily inside each stratum subject to the released margins. A feasible nonnegative integer table can be expanded into requests by filling that many positions of the corresponding stratum. No hidden rounding of probabilities is needed.

1. **Scores** adds only the overall M and C counts. If M has T successes and there are N requests, X ranges from max(0,T+G−N) to min(T,G). Use the analogous range for Y independently. For each X,Y the intersection H can be any integer between max(0,X+Y−G) and min(X,Y). For the extrema of any one pattern, recode either bit to its complement so that the pattern becomes the intersection. The smallest intersection uses the two lower success bounds after recoding, the largest uses the two upper bounds. This justifies testing the four corners and the two intersection endpoints.
2. **Paired** adds all six global two-arm success tables. In particular it fixes every number correct under one arm and wrong under another. For M let A count successes at B=0 and D successes at O=1. In stratum order its four success counts are A−X, X, T−A−D+X, D−X. Enumerate X satisfying all four capacities and do the same for C and Y. For each choice form the four integer intersection intervals as above. Their sum is a contiguous integer interval since unit increments are possible in every nonconstant one. The released M,C intersection must fall in the sum. Intersect the gain interval with the released intersection minus the sum of the other three intervals. Each endpoint suffices because the targets are affine in H given X,Y.
3. **Paired plus cluster scores** also preserves the four arm totals on every receipt pair. Within a group enumerate all placements of M and C, keeping those totals. Each option has net d on the gains and a five-vector v of joint success counts in order BM, OM, BC, OC, MC. Let V be the required sum of v. A proposed solution chooses one option per group, attains V and gives a witnessed net. For a sign s of +1 or −1, integer prices p and positive integer denominator q, an upper bound on s times that net for *all* feasible arrangements is the floor of

       [p · V + sum over groups of max over options (q s d − p · v)] / q.

   Expand p · V as the sum over chosen options to see the bound. When equality holds a witness is optimal. The solver finds prices and candidate assignments. Independent checking exhausts all choices in each eight-request group and uses integer arithmetic only. This refinement preserves the complete resampling distribution of the four unconditional scores under any common sequence of cluster multiplicities. It need not preserve within-request dependencies across widths or the flag-specific analyses.
4. **Cluster pairs** instead releases each of the six tables separately within every group. Apply the second calculation within groups and add the attained extrema. This includes both previous forms of paired disclosure.
5. **Triples** is a different refinement of the second release. All four three-arm tables give X and Y and hence the net exactly. They can leave H unknown. Two compatible tables differ by a scalar multiple of the alternating parity vector because the sum along each binary axis is zero. Conversely such a perturbation preserves every triple. The greatest and smallest integer amplitudes are exactly those at which a cell reaches zero.

Extrema apply one target at a time. The program supplies witnesses at both ends. No assertion is made that all intermediate integers occur or the same completion works for two different targets. All scores, margins and labels condition on the observed request set including misroutes, flagged requests and both equal-amount pairs.

## Reproduce

Use Python with assertions enabled and the [search dependencies](requirements-search.txt). The bundled binary inputs suffice. Where a key contains f1, n1 or n4 it means 96 sites at total 384, 96 sites at total 96 or 384 sites at total 384 respectively. The two schedules end at exactly the same n4 calls. The name repeat_any denotes the second execution from [the numerical checks](STRENGTH.md). These tables use all its observed grades without dropping ties or caps.

~~~sh
python -m unittest discover -s tests -p 'test_*margins.py'
python -m analysis.grade_reports
python -m analysis.grade_reports --certificates > base-tables.json
python -m analysis.combined_margins
python -m analysis.combined_margins --certificates > paired-tables.json
python -m analysis.combined_margins --check paired-tables.json
~~~

The first certificate uses 16 entries, with B,O,M,C in order from the high to low bit of the index. Each group has eight entries in the underlying request list. The combined check accepts alternate optimal assignments if all supplied witnesses and bounds verify. Rediscovering the assignments uses SciPy. Checking the recorded price certificates needs no optimization software. The returned gap is measured in requests. A positive gap would leave an unresolved bound.

## Rebuilding the earlier trace classes

The raw builder described in [Recovery](RECOVERY.md) expects a complete work directory. This includes the CORD index and checked parent jobs pceval3, pcdev3, rksm3, rksm7, skysm3 and skysm7 as well as the four measured directories. The analysis reads the packaged data. Compare decoded files explicitly after a raw rerun in a clean workspace.

~~~sh
python -m rerun.joint_traces --work work
python - <<'PY'
import gzip,json
from pathlib import Path
def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))
for reader in ('3','7'):
    name='joint'+reader+'.json.gz'
    assert read(Path('work/graded/switches')/name)==read(Path('data/switches')/name)
PY
python -m analysis.joint_traces
~~~
