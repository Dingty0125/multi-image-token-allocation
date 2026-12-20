# Reconstructing model outputs

The [main guide](README.md) covers CPU analysis of the included grades. This document describes the more expensive path from public inputs to new model outputs. Use a separate writable directory for each software version or deliberate change to the execution settings. All commands below assume the reproduction root and the default local directory `work`.

For the separate 7B interventions see the [eight-reading sequence](FACTOR.md) and [shared prediction sequence](HINT.md). They use the same photo indices, with disjoint evaluation pairs across those two studies and separate working directories.

For the [matched site study](MATCHED_S.md), the [all-sites study](HARD_ALLOCATION.md) and the [independent suffix multipliers](SPLIT_WEIGHTS.md), keep each measured execution with its own development run and manifest. Their guides give the model jobs, replay checks, exports and instructions for comparing responses across executions. The [replacement audit](REPLACEMENTS.md) can be run without any model files.

## Environment

The inference programs were run on one NVIDIA RTX 3090 with 24 GB of memory, using Python 3.12 and PyTorch 2.8.0 with CUDA 12.8 wheels. Use a compatible driver and installation of Python. A clean environment is recommended. For example, on a Linux machine with a working CUDA driver the setup commands are as follows.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m rerun.doctor
```

The doctor checks module digests, stages the programs in a temporary directory, imports them with GPU visibility disabled and parses the job arguments. It does not run a forward pass. Use a development check for every new model, hardware configuration or edited intervention. Keep Python assertions enabled.

For the paired 7B photo readings on familiar and single-cue pairs, use the [photo reconstruction](PHOTO_MATCH.md#regenerate-from-source-assets). The plan for `fmnew7` includes the original preview and grid dependencies. It evaluates both starting times and both layouts for each request.

The [four-mask study](PREFIX_ROLES.md#regenerate-from-source-assets) uses the same 7B photo inputs. Run the complete earlier photo plan first. The names `qrsm7`, `qrseen7` and `qrnew7` refer to the development, Familiar and Single readings with 22 independent prefix rows. Regenerate all three as a group when changing the reader.

The [eight-reading study](FACTOR.md#regenerate-from-source-assets) uses a fresh work directory and a separate text-matched photo sample. Start with `fxsm7` for an ungraded check before `fxtext7`. It needs the photos and 7B checkpoint. Each question has both layouts, both possible predicted slots and every combination of counts, prefix and suffix weights.

The [complete photo comparison](EIGHT_CHOICES.md#regenerate-from-source-assets) uses a separate work directory to run all eight settings on the original Familiar and Single requests. Run `fpsm7` for the ungraded development check, then `fppair7`. Only a historical comparison needs the earlier photo runs. The guide keeps those runs separate.

If you want the two starting times on original document questions, follow [the paired model procedure](PAGE_ONSET.md#reconstruct-the-18-readings-with-model-weights) in this environment. It needs pages and three checkpoints. For a CPU-only check use the first section of that guide.

The [document suffix comparison](NEUTRAL_PAGE.md#recreate-the-readings-from-model-assets) adds five readings at each of two ratios. Its four new jobs reuse the earlier document inputs. The earlier 18-row runs are needed only to count historical differences.

## Select the inputs

The following commands print asset and job plans. They do not schedule inference or download models.

```sh
python -m rerun.inputs list receipts 3b
python -m rerun.inputs list receipts 3b 7b
python -m rerun.inputs list photos receipts pages charts 3b 7b smol2
python -m rerun.jobs rksm3 rktrain3 rksm7 rktrain7
```

The first two inventories require approximately 9.83 GB and 26.42 GB of files, respectively, and the full inventory approximately 41.31 GB. Allow extra space for the environment, indexes, local predictions and temporary files. The [asset manifest](rerun/inputs.json) pins model and dataset revisions, sizes and SHA-256 or Git blob digests. For each printed path place the file under `work` or use the optional fetcher. The [model and data providers](#providers) govern access and licensing.

The next sequence prepares a 3B receipt rerun. Omit the fetch command when assets are already present, or append `--mirror` to it to try the configured Hub mirrors. Mirrors are checked against the same byte manifest. The VQA archive has a separate origin. The fetcher uses public links only and ignores ambient proxy settings. If the network needs an account or a proxy, prepare the pinned assets separately and run verification. Neither model inference nor scoring needs an external connection once the files are staged.

```sh
python -m rerun.inputs fetch receipts 3b
python -m rerun.inputs verify receipts 3b
python -m rerun.inputs index receipts
```

The index builder filters receipt records and creates the deterministic private input index. Keep that index local, since it contains original item names and references. The inference launcher verifies stored index checksums and stages a copy of the pinned inference programs in `work`. A script edited without a matching recorded digest, an existing different staged file or an incomplete result directory stops reuse. Retain interrupted runs for diagnosis. A separate path can be supplied with `--work` on input, job and regrading commands.

The [weighting guide](ONSET.md) includes a replay from the four 288-site grids with both weighting procedures and describes the paired-order test. Run the CPU examples first to check the result without any model downloads. The same guide covers the ten photo annotations and the 3B receipt comparison using `oism3` on a development pair and `oitrain3` on the 186 additional pairs. Inspect `python -m rerun.jobs oism3 oitrain3` for the dependency list. The first job checks the two weighting schedules and the copy intervention together.

## One development check and the receipt replication

```sh
python -m rerun.jobs rksm3 --run
python -m rerun.native_check rksm3
```

Inspect the one-pair development block before proceeding. This job also prepares a dependency with 39 development pairs. Check that the selection and masks are reproducible, and compare native-weight direct answers against the split-prefix controls. The original development checks have differences in the emitted strings even when the first choices agree. Save grade changes and any changes in stop lengths. All main off-diagonal comparisons use the same split execution in all four cells. The table records the numbers of changes for the original development inputs. The receipt check in the 186-pair replication and the earlier rate check share their development pair. They provide one observation per reader. The page control concerns a single question per reader. No population drift rate follows from this sample.

| Check | Direct comparisons | First choice | Text | Length | Primary grade | Exact grade |
|---|---:|---:|---:|---:|---:|---:|
| Photos 3B | 96 | 0 | 0 | 0 | 0 | 0 |
| Photos 7B | 96 | 1 | 1 | 0 | 1 | 1 |
| Receipts 3B | 96 | 0 | 4 | 1 | 1 | 2 |
| Receipts 7B | 96 | 0 | 6 | 5 | 0 | 2 |
| Pages 3B | 12 | 0 | 0 | 0 | 0 | 0 |
| Pages 7B | 12 | 0 | 0 | 0 | 0 | 0 |

```sh
python -m rerun.jobs rktrain3 --run
python -m rerun.receipt_rates rktrain3
python -m rerun.competitors rktrain3
python -m rerun.switches rktrain3
python -m rerun.overlap
python -m example.diagnose export rktrain3 --schedule fixed --source work/graded > work/fixed.csv
python -m example.diagnose check work/fixed.csv
```

The completed run includes 49 outputs per request, 1,488 requests, a 3B preview and replay checks on 36 earlier pairs. The CSV exporter uses the new grades. It can check the general four-cell protocol even if numerical reproduction is imperfect. Run `python -m rerun.receipt_rates rktrain3 --require-identical` to compare all exported grades against the archived record. The extra flag requests exact reproduction, so it may fail across hardware or software versions.

To extend to 7B, first stage the 7B files and check them. The 7B reader reuses the 3B preview. Apply the same separation between the development block and full run, then regrade the results.

```sh
python -m rerun.inputs fetch 7b
python -m rerun.inputs verify receipts 3b 7b
python -m rerun.jobs rksm7 --run
python -m rerun.native_check rksm7
python -m rerun.jobs rktrain7 --run
python -m rerun.receipt_rates rktrain7
python -m rerun.competitors rktrain7
python -m rerun.switches rktrain7
```

## Original panels

Prepare `photos`, `receipts`, `pages`, `3b` and `7b` for both matched sweeps. The separate ordinary document comparison also needs `smol2`. Named jobs without `--run` print a dependency plan. Check the exact requirements of the selected plan and prepare only the necessary files. Commands for obtaining them follow the receipt example.

```sh
python -m rerun.inputs index photos receipts pages
python -m rerun.page_provenance
python -m rerun.jobs khsm3 kcsm3 kdsm3 khsm7 kcsm7 kdsm7
python -m rerun.jobs kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7
python -m rerun.jobs mheval3 mheval7 mceval3 mceval7 mppeval3 mppeval7 mppevals
```

The page provenance check independently verifies the content and order of the indexed rows against the local Parquet distribution. It cannot establish byte identity with a separate release. Add `--run` to the development plan. Use `python -m rerun.native_check khsm3 kcsm3 kdsm3 khsm7 kcsm7 kdsm7` to review the development outputs before running the two evaluation plans with `--run`. A completed job is reused only if the stored file digests still match. To export results from completed runs, use the following commands.

```sh
python -m rerun.rates kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7
python -m rerun.rate_limits kheval3 kceval3 kdeval3 kheval7 kceval7 kdeval7
python -m rerun.score mheval3 mheval7 mceval3 mceval7 mppeval3 mppeval7 mppevals
python -m rerun.ordinary mheval3 mheval7 mceval3 mceval7 mppeval3 mppeval7 mppevals
python -m analysis.ordinary --data work/graded/ordinary --grid work/graded
```

The original grid regrader writes its records directly under `work/graded`. The reference distribution uses `data/grids`. Rate and limit tables have their own subdirectories in both layouts. The commands in the [rates guide](RATES.md) read the bundled arrays unless a local source is explicitly selected. The [receipt guide](RECEIPTS.md) lists the extra dependencies to regenerate the cue score file.

## Providers

* [VQA v2](https://visualqa.org/download.html) and [COCO](https://cocodataset.org/) provide the photographs, object and question annotations. Image files and complementary pairs follow the pinned manifest.
* [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) supplies receipt images and transaction annotations. The questions and grouping used here are constructed.
* [MP-DocVQA](https://huggingface.co/datasets/rubentito/mp-docvqa) provides the original questions. The pinned [Parquet distribution](https://huggingface.co/datasets/jasberr/MP-DocVQA/tree/3e070b8632f856d5d4f6b34f329b1be947bdaeb3) supplies the validation rows used by these programs.
* [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) is used in separate chart controls.
* [Qwen2.5-VL 3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [Qwen2.5-VL 7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [SmolVLM2 2.2B](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) are the frozen checkpoints.
