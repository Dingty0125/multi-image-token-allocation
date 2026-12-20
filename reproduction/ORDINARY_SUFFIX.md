# What recovers the same corrections on O's prefix?

In [the all-sites experiment](HARD_ALLOCATION.md), Hard gets some answers right that O misses. On precisely those requests, Z often gets the answer right while reading the original O prefix. Which part of the suffix change matters? This follow-up fills the two missing cells on the O prefix. The [earlier split](SPLIT_WEIGHTS.md) used the prefix of 101, which changes the weights before the question.

## Treatment and cohort

The preview selects one of the two displayed photos. O keeps 252 visual positions for that photo and 36 for its partner. All four cells compute the same prefix with unit weights. Each subsequent question or decoding query multiplies the exponentiated attention logits of the retained keys by the factors below, before normalizing. Text has unit weight. Zero masks a visual key.

| Rule | Predicted | Partner | Sum over 288 visual positions |
|---|---:|---:|---:|
| O | 1 | 1 | 288 |
| D, mask only | 1 | 0 | 252 |
| U, boost only | 8/7 | 1 | 324 |
| Z, both | 8/7 | 0 | 288 |

These are nominal sums. Changing the mask changes normalization and can change later states and generated tokens. It cannot remove partner information already in the prefix. A sign describes a particular intervention, without identifying the evidence the model used. Equal positions imply neither equal attention mass nor equal wall time.

Each batch generates all 18 physical readings before scoring. Undo the row permutation. In policy order B, D, Z, Hard, 101, X, O, U, read zero-based columns `4 14 5 16 15 6 8 7` for a first-photo preview and `4 12 3 10 11 2 0 1` for a second-photo preview. The orientation uses only the preview. The three duplicate rows check repeatability. A request gets one vote, including a wrong preview. The U arm in this guide means boost only. The U panel names a collection of pairs.

Familiar contributes 136 calibration pairs. Combine the other 557 pairs, 3,132 requests. Define E in this run as O wrong and Hard right. Every request where O repairs B is outside E. No counts from another run enter E or its estimates. The question was motivated by earlier results on the same requests. This is an exploratory comparison.

## Recompute from the archived grades

Run from the directory containing this guide, using Python with assertions enabled. The three analyses use the standard library. Save the first JSON under a fresh name.

~~~sh
python -B -m analysis.ordinary_suffix > ordinary-results.json
python -B -m analysis.ordinary_distribution ordinary-results.json
python -B -m analysis.ordinary_patterns
python -B -m unittest discover -s tests -p 'test_ordinary_suffix.py'
~~~

The two paths from O to Z each add up to the same total change. Check both gross directions as well as the net. The joint table D-Z uses 00, 01, 10, 11 in that order. Thus 01 counts only Z correct, and 10 counts only D correct. The signed interaction is Z minus D minus U plus O. Its five frequencies range from −2 to +2 in order. In the pattern output, eight bits denote O, D, U, Z, Hard, 101, X, B in that order. Missing patterns have zero count.

The fixed family contains twenty signed counts.

* Compute D−O, Z−U, U−O, Z−D and the interaction for all requests and separately for E. A contribution outside E is zero in the latter five tests.
* On E sum twice the grade minus one for D, U, Z, 101 and X. A positive result means a majority of these particular corrections.
* On E compute Z−101, X−Z, X−101, D−101 and D−U.

Draw whole pairs with replacement within each panel at its own size, 157, 226 and 174 pairs. Keep all zero contributions. Each integer radius is the smallest symmetric one covering at least 399/400 of its exact empirical distribution. The union bound gives at least 95% simultaneous empirical coverage. The distribution checker reconstructs the integer masses independently. Separately, allow either grade for every capped or tied trajectory, sharing that grade across all appearances on a request. Recompute E under each assignment. A directional conclusion requires both ranges strictly on the same side of zero. An unresolved contrast does not establish equality. The checks describe these panels and this specified family.

## Repeat the model experiment

Use the [environment and licensed inputs](RERUN.md) in a fresh work directory with the offline 7B reader. Inspect the plan before starting. Use a single free device, at least 3 GiB free disk and the recorded assets. Finish the one-pair check first.

~~~sh
python -m rerun.inputs verify photos 7b
python -m rerun.inputs index photos
python -m rerun.jobs oseval7
python -m rerun.jobs ossm7 --run
python -m rerun.check_ordinary_suffix_tokens --work work ossm7
python -m rerun.ordinary_suffix ossm7 --work work
~~~

Check both row orders, the 180 split replays, whole-prompt cosine above 0.99, top-token changes and the memory logs. Require peak reservation below 90% and observed free memory at least 10%. The original worker limits were 600 and 7,200 seconds. The launcher reserves two seconds within each limit. Preserve any failed attempt. Use one primary run and score only after all 693 pairs finish.

~~~sh
python -m rerun.jobs oseval7 --run
python -m rerun.check_ordinary_suffix_tokens --work work oseval7
mkdir -p work/comparison/ordinary_suffix
python -m rerun.ordinary_suffix oseval7 --work work --save work/comparison/ordinary_suffix/oseval7.json.gz
python -m analysis.ordinary_suffix --data work/comparison
python -m analysis.ordinary_patterns --data work/comparison
~~~

Append `--require-identical` to the scoring command to require equality with the archived grades. To check raw trajectories across runs, place both earlier primary jobs, their inputs and manifests in a previous work directory named `prior`. Run `python -m rerun.ordinary_suffix_link work prior` and compare with [the recorded differences](data/ordinary_suffix/links.json). The earlier all-sites run shares fourteen physical rows and six selected policies, and the earlier balanced split shares twelve rows and five policies. Compare previews, first steps, trajectories, grades, flags, choices and E separately. Never transfer the same-item conclusion to a changed cohort or count an unchanged rereading as an independent sample.
