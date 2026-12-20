# Resource measurements on development inputs

Measure already loaded weights and resized images in CPU memory. Force four greedy decisions and ignore early stops for timing. Synchronize the GPU. A first-logit time measures the interval to the first result before deciding a token. The complete four-decision interval includes three incremental decoder steps. The traces include the checks, framework paths and instrumentation in these programs. Local measurements will vary.

## Single reads and reuse

The comparison uses the first order of 16 photo pairs, 16 receipt pairs, 24 chart pairs and 32 development document components. In the many-page document test, the selector scores all pages and the reader takes the top two or just the winner. The separate two-page study has its own measurement protocol. Warm each tested path on the first input. Run two paired repetitions per input with a cyclic schedule and its reverse. The code records times for each stage, allocator peak and increments, key counts and preview text.

* The direct paths are dense, equal, probe and hard. Hard charges a fresh preview, allocating the reader budget entirely to the winner. Probe includes the cost of scoring the complete input.
* B, M, O and E use math SDPA with split prefix caches. B retains a balanced layout. M uses it with predicted coefficient sums. O has the predicted physical allocation. E chooses a single source. The role of the preview depends on the mode. For example, B needs a preview to find two candidate pages in a longer document, but none to retain both images of an existing pair.
* In a two-image gallery the second question can reuse image preparation. Compare a fresh prefix with saved prefixes. B and M keep one prefix. O and E keep both possible prefixes. The saved path also stores retained preview features and coordinates as necessary. The two-use total charges gallery preparation and cache construction before the two calls. Detector work is still charged on every call that needs it. Timings with the same policy rebuilt on frozen features are separate from cold reads. Multiple-page documents have only one timed request and no reuse results.

The statistical unit is the input pair or component. Average repetitions first. Use 10,000 paired resamples with seed 261216 and simultaneous maximum absolute standardized deviations on the 56 document comparisons or 86 two-image comparisons per configuration. Timings are in milliseconds and storage in bytes.

## Layerwise pruning

Use eight development chart pairs and eight two-page presentations from the document development data. Measure Dense, a physical cut with standard reading (Raw), its split-prefix version (O), equal coefficient sums (C) and a two-order mean (S). Each query starts from the intact prompt. Pruned reads use two intact layers and compact subsequent layers. S also charges two intact layers on the opposite presentation. The prefill key/value count is a sum of occupied positions over layers. Multiply by the per-layer tensor footprint for keys and values. The three subsequent steps append one position per layer each. Reported KV bytes refer to the end of prefill. They omit allocator overhead and are separate from peak allocation. CUDA events around layers and total synchronized wall time measure different scopes. This small instrumented panel is descriptive.

## Local commands

```sh
python -m rerun.jobs lhdev3 lcdev3 lqdev3 lddev3 b2ldev3
python -m rerun.service lhdev3 lcdev3 lqdev3 lddev3 b2ldev3
python -m analysis.service lhdev3 lcdev3 lqdev3 lddev3 b2ldev3 --graded work/graded
```

The plan prints by default. Add the explicit execution option after preparing inputs on a CUDA host. Select the completed runs of interest. The analysis without `--graded` reads recorded measurements from `data/service`. A fresh measurement should be made in a new work directory. Timing values are specific to the system and cadence of each run.
