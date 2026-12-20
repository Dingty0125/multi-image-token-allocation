# Spatial allocation across two reader families

This test freezes both the 3B preview signal and which way it points. The signal still uses the earlier saliency-based preview. The changed priority operates only when reading. Compare the existing 3B saliency results with new spatial 3B readings, then the latter with a SmolVLM2 2.2B reader. Both new readers receive the same two canvases before their model-specific preprocessing. The SmolVLM2 path uses two checkpoints, including the Qwen selector. This comparison changes the tokenizer, processor, visual features and decoder together. It cannot isolate model architecture.

The spatial rule starts at the closest grid point to the center. Repeatedly add the point maximizing its squared distance to the nearest selected point. Lower row-major indices break ties. For SmolVLM2 take that site on each of five 9 by 9 tiles in processor order before the next site. For Qwen use a single 24 by 16 receipt grid or 16 by 24 photo grid. Preserve the selected sites' original positions, sequence order and all text and separators. Counts are matched in absolute units. Keeping 96 and 384 of the 768 Qwen visual sites retains 12.5% and 50%. The same counts retain 11.85% and 47.41% of SmolVLM2's 810 sites.

Use the [four interventions](RATES.md) with two possible orientations. The 21 unique readings cover fixed and native totals at K = 96, and the common total at K = 384. Three additional direct readings use the complete pair or 384 positions from either source alone. The single-source controls retain the two-image instruction and markers and use no key bias. For SmolVLM2 the single-source control still drops 21 sites on that source. The 21 crossed readings use math SDPA. The three direct diagnostics and reference calls leave kernel selection to the framework. The smoke test compares unpruned generation with the unmodified model API, checks forward and reverse batch order and tests the 48 native unweighted readings against direct decoding across eight requests. Review these controls and the feature checksums in both orders before interpreting a full panel. In the anonymized records, `first` flags ties at the first decision and `tie` flags ties at any decision up to and including stopping.

Print the development plan first. Execute each development job separately as described in [the setup guide](RERUN.md) and run its corresponding check before starting the full evaluation on that reader.

```sh
python -m rerun.jobs ezsm3 zxcsms
python -m rerun.encoding ezsm3
python -m rerun.geometric_check zxcsms
```

The initial Qwen receipt smoke (`zxcsm3`) failed when separately encoded visual features were compared with a joint stock generation. Its recipe remains available for diagnosis. Use the [matched encoding gate](ENCODING.md) for the two Qwen receipt panels. Review its two feature layouts and both priorities. The following describes the original checks used for SmolVLM2.

The check compares the full stock generator and the unpruned read on eight prompts. It then checks 48 unweighted direct reads against their split counterparts. The exception list indexes display, prompt, retained count and output index, with just display and prompt for full reads. Indices start at zero. Index 0 divides sites equally, 3 favors the left image and 6 favors the right. The value field counts changes after parsing the amount or normalizing the photo answer. The grade field counts changes in correctness. Inspect first choices, decoded text, stopping length and grades separately. Preserve disagreements in the analysis.

From the code root, print the main GPU plan with the first command. Executing that plan requires the public indexes, cached assets and the explicit execution option described in the setup guide. Use the other commands to grade from a local run, and compare against the tables supplied with this study if present.

```sh
python -m rerun.jobs zxtrain3 zxtrains
python -m rerun.receipt_rates rktrain3
python -m rerun.geometric zxtrain3 zxtrains
python -m analysis.geometric train --graded work/graded
python -m analysis.geometric train --json
```

Use `--require-identical` with the two regrading commands for exact table checks. Without `--graded`, the analysis reads the supplied tables. The registry also covers optional comparisons on the earlier 36 receipt pairs (`ceval`) and 136 photo pairs (`heval`). Those comparisons use the previous `kceval3` or `kheval3` table regraded with `rerun.rates`. Each panel has its own family. A registry entry alone says nothing about completed experiments.

Each anonymized table stores matches to either source, failed parses, ties and cap indicators for all 24 columns. For photos a failed parse denotes an empty normalized answer. Other-source matches exclude rows with identical references, separately for each score rule. The selected summaries use the signed preview. The annotated summaries instead use the target source as a diagnostic and are never used to choose a reported prediction.

On each panel, use 10,000 whole-pair bootstrap resamples shared across readers, seeded at 261232. The simultaneous 95% intervals cover 25 effects using the maximum absolute standardized deviation. These are the fixed and native low gaps, the common high gap and both high-minus-low differences under each of three settings, plus the differences of these five quantities on changing the priority and on changing the reader. A reversal requires simultaneous support for a negative low gap, a positive high gap and a positive change. The gap is M minus C. The fixed-total analysis is primary. Each scoring rule forms a separate family. As a symmetry check, flip pair-level signs in 99,999 draws with seed 261233, include the observed arrangement, and adjust by Holm. Constant columns remain descriptive and consume one comparison with probability one in the adjustment.
