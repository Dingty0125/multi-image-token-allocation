# Checking the annotation release

The [main label experiment](TRANSFER.md) uses anonymous label-frequency records. Three versions of MMLongBench-Doc provide a sensitivity analysis of the single-evidence condition. These are overlapping revisions of one benchmark. In each file, group by document identifier and exact question bytes before filtering. Require exactly one distinct nonnegative evidence identifier on every row for the same input and agreement on the identifier. Require at least two retained inputs per file. Weight those files equally and their eligible inputs uniformly. Repeated references do not create new questions. An extra null action accommodates unmentioned pages. Results at an own score of 80% are hypothetical.

The comparison uses equality of identifiers. A single consistent permutation or offset within a file cannot change it. A correction for one question can change it. A [report of possible indexing problems](https://github.com/mayubo2333/MMLongBench-Doc/issues/13) mentions 22 documents, including cases where the numbering may already be correct. The issue sensitivity removes every named file present in a version. A separate index sensitivity removes whole documents with a zero index or a repeated integer in an evidence list. The stricter condition can change which questions are eligible. No proposed label edits were applied.

For a fixed cohort and weights, let Δ be the weighted mean total variation between the old and new categorical label distributions of an input. Couple each old and new label by drawing their common probability mass first, using the residual distributions for the remaining probability. The chance of a changed label is the total variation distance, since the residual distributions have disjoint supports. Couple two distinct questions independently given their identities. Their agreement can change only if at least one of the two labels differs. Since both marginals have the same input weights, the agreement probability p changes by at most 2Δ. At a feasible localization floor of 4/5 the agreement bound in [TRANSFER.md](TRANSFER.md) makes J₀ positive whenever p > 3/5 and negative whenever p < 1/5. The reported radii are **strict sufficient tolerances** for preserving a direction. They apply only below the given radius with unchanged eligibility and weights. They need not be the smallest perturbations capable of changing a conclusion.

## Run from the code root

Install [the analysis dependencies](requirements-analysis.txt) and use the bundled anonymous records.

```sh
python -m analysis.transfer_versions
```

To inspect an individual certificate add `--record` followed by a record digest from that report. The label identifiers are locally renumbered within each document and raw question text is absent. The analysis checks against the [original record projection](data/transfer/annotations.json.gz).

To rebuild these records from public distributions, install [the regrading dependencies](requirements-regrade.txt). Download the files under these names in `work` using the exact [GitHub blobs](rerun/annotation_versions.json) and the [Hugging Face revision](rerun/external_pages.json).

| Local name | Pinned release |
| --- | --- |
| `mmlongbench-doc.parquet` | [Hugging Face](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/blob/2ff6aa9237fc777b6627dc57a486e9225ac5fb86/data/train-00000-of-00001.parquet) |
| `mmlongBase.json` | [GitHub original collection](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/data/samples.json) |
| `mmlongV2.json` | [Revised collection](https://github.com/VectifyAI/MMLongBench-Doc-V2/blob/3aba3c6831a432ee882f763435f9ebe92ab75ed9/data/samples.json) |
| `mmlongBefore.json` | [Original archived by the reviser](https://github.com/VectifyAI/MMLongBench-Doc-V2/blob/3aba3c6831a432ee882f763435f9ebe92ab75ed9/data/corrections/samples_v1.json) |

```sh
python -m rerun.annotation_versions --work work
```

File hashes are verified first. Only document name, question and evidence identifiers enter the analysis. The comparison with the reviser's archived original is a multiset comparison on these three fields. The exact-key comparisons precede the within-document repeat filter. The experiments on the external annotation versions involve no model predictions.
