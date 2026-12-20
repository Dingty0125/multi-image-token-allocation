# Numerical resolution of the visibility comparison

The [photo selection analysis](VISIBILITY.md) uses the 95,001st of 100,000 ordered maxima with a scale estimated from that batch. It gives a lower endpoint of 0.00282272 requests for Familiar QQ. This prompted two extra calculations on the same observations. Neither changes the first result.

## Replay

Run the following in this directory with the analysis environment and assertions enabled. Read the JSON on standard output. No photographs, network, GPU or new judgments are needed.

```sh
python -B -m unittest discover -s tests -p 'test_visibility*.py'
python -B -m analysis.visibility
python -B -m analysis.visibility_limit --full
python -B -m analysis.visibility_certificate
```

Omit `--full` to recompute the simulation summaries using the stored [batch counts](data/visibility/integration.json). With the option, also regenerate every batch and compare the resampled totals by their digest and all reported fields by equality. Failure stops the run. The last command is deterministic. It uses the [individual letters](data/visibility/observations.json) and original photo grids, independently of the stored batches.

## Two ways to integrate the same resampling law

For the finite calculation, draw 64 consecutive batches of 100,000 with NumPy PCG64 seed 261497, without reseeding. Within each, process Familiar, Single, Two cues and U in that order. All five sets of results, including the pool, share the pair draws. Each batch applies the original rank and sign rule to its own estimated scales. The joint condition requires PP negative and QQ positive in both Familiar and Single with both the band and the separate regrading range excluding zero. It holds in 51 batches. Familiar QQ is the only variable decision.

For the limiting calculation, use the exact variance V of each net under whole-pair sampling with replacement. Within a panel this is the sum of squares of the pair contributions less the squared sum divided by the number of pairs. For a pool add the variances across panels. Let Z be the largest of 15 squared deviations from the observed totals, each divided by its own V. At a given observed net x, consider a = x²/V. The lower 95th percentile of Z is strictly below a exactly when Pr(Z < a) is at least 0.95, since this distribution has finite support. Ties fail the strict comparison.

The simulation report gives both strict and inclusive counts over all 6,400,000 draws with these fixed scales. For 99% simultaneous Monte Carlo intervals, invert the binary relative entropy bound n D(f || p) ≤ log(6000), where f is the observed fraction and p the probability. This budgets 0.01 over 60 tails for ideal independent simulation draws. The probability fields `limits`, `inc_limits` and the certificate's `strict` bounds use units of 10⁻⁹, rounded outwards. For Familiar QQ the strict count is 6,100,606, versus 6,108,684 with ties. The strict interval is [0.952870688, 0.953567044].

## Deterministic bounds

At each threshold obtain the 15 marginal probabilities of reaching or exceeding it with the exact integer histograms in [photo_pool](analysis/photo_pool.py). Subtracting their sum from one suffices for 13 terms. For U QQ, choose one event per panel in `independent`. Simultaneous avoidance implies avoidance of those four, whose probabilities multiply by independence across panels. The resulting upper bound is 0.872404389.

For Familiar QQ, a is 17/2. The basic lower bound is 0.945099521. Use [Hunter's tree bound](https://doi.org/10.2307/3212481) to add lower bounds on 14 pairwise event intersections. Every nonempty set of occurring events induces a forest with fewer edges than vertices. Hence the sum of event indicators minus the sum of edge indicators bounds the union indicator from above.

Read the per-coordinate integer cutoffs in `cuts` in the same order as `names`. An event occurs strictly outside the cutoff in either direction. Each edge contributes at least `lower` divided by `scale`. Eight edges use the independent histogram of one panel and its complement in a pool. Six use a joint integer recurrence starting at 2⁵⁴ units of mass. At every draw discard paths outside the stored rectangle and round cell masses down. Nonnegative updates give a lower bound at every step. The combined probability is at least 0.950743303. See [the recurrence](analysis/visibility_certificate.py) and the visibility appendix for the centering convention and proof.

The calculation decides a sign for the fixed empirical law. It does not calibrate sampling coverage on future photographs, grade uncertainty or the chance that a cue truly singles out one image.
