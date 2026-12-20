# Comparing two implementations at the same nominal setting

This check accompanies [the per-image controls](MIXED.md). It is descriptive. Use the two completed grade archives for both readers and the original joint-encoding controls.

```sh
python -m unittest discover -s tests -p test_matched_gaps.py
python -m analysis.matched_gaps
```

For new grades replace the last command with `python -m analysis.matched_gaps --graded work/graded` after reconstructing both encoding and mixed archives. The analysis uses the same predicted side for each policy, including the 16 errors. The two letters denote rankings for the indicated and remaining images, respectively. S means saliency and G means the spatial order. B divides the retained locations equally. O gives the indicated side seven eighths. Native total coefficient units equal the number of retained locations. Each retained position thus has unit multiplier in both policies.

The output pairs the ordinary direct call with the implementation using split attention at the same width and nominal total. These paths differ in arithmetic and batching. An arm with one image has no split comparison. The M and C interventions require the split path. At width 96 a fixed total of 384 changes every visual logit relative to text, so this implementation comparison excludes that setting.

The 64 rows cover two grades, two readers, two widths and eight contrasts. Counts use 1,488 requests per row. Subtract the second arm from the first. `split_minus_direct` subtracts the ordinary net from the split net. The absolute shift cannot exceed `bound`, the sum of the two mismatch counts. `shared_sign` is positive or negative one for a shared strict direction and zero otherwise. The original family of simultaneous intervals applies only to the direct comparisons.

For a request with direct and split differences d and s, switching implementation on that request for **both** arms gives extremes min(d,s) and max(d,s). Summing gives `coupled`. If the choice may also depend on the arm, `independent` takes the minimum left and maximum right for the lower bound and the reverse for the upper. Its width is exactly the sum of the two mismatch counts. Each endpoint is attainable on the observed table. The three `flags` ranges additionally let each tied or capped output receive either binary grade. For `coupled_flags` the two policies still use the same path for each request. These choices may use the resulting grades. The bounds describe this table only and give no guarantee for another execution.
