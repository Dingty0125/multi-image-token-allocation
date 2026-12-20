# What if the two previews missed equally often?

The [overlap study](SITE_CREDIT.md) counts the improvements that Z and Hard make over O on the same request. Photographs and documents have different previews. One possible concern is that their rates of disagreement with the annotations differ. This retrospective check changes the weight of existing disagreements, with no change to any reading or to the original tests.

From this directory use the analysis environment.

~~~sh
python -B -m analysis.preview_mix
python -B -m unittest discover -s tests -p 'test_preview_mix.py'
~~~

## Which records get more weight?

Use all three selected calls for each record. The prediction agrees or disagrees with the constructed target photo or annotated reference page. The annotation is used only to report agreement. Never change the choice. An answer could have support elsewhere in the input.

Originally each photo request has weight 1/3132. Each page record has weight 1/(173 times its original component size). Let p be the total original mass of disagreements in the panel. For a new mass q, multiply each agreement weight by (1 − q)/(1 − p) and each disagreement weight by q/p. This retains the original proportions within each stratum. It can change the total weight of an individual component. In particular, setting q to zero keeps the actual agreements and drops the others. It does not simulate a perfect predictor.

Compute G for improvements of Hard over O, R for the part shared with Z and C = 2R − G, each in points out of 100. Mix the totals before taking a ratio. If G is zero the fraction recovered is undefined. At the original miss mass this must recover the previous scores and limits, rescaling the photo counts by 100/3132.

## The interval and the four checks

Take q from zero through the larger of the two observed miss masses. Write A for a mean on agreements and B for the same mean on disagreements. Its value at q is (1 − q)A + qB. The original signed contrast reaches zero at A/(A − B) when the two values differ and this number belongs to [0,1]. A constant contrast is either always zero or never zero.

For each fixed choice of grades and scale this line attains both extremes at endpoints. Check those two masses under four separate rules.

1. Keep the original grades.
2. At the original scale free the tied and capped calls. Use the vertices described in [site credit](SITE_CREDIT.md). Reuse each grade in the entire expression.
3. Keep the grades and apply any common nondecreasing transformation fixing zero and one. As in the [grade sensitivity check](CREDIT_SCALE.md), a cut attains either extreme. Use a single cut for both strata on the union of positive levels plus one.
4. Allow both changes, using both possible bits at the cut for each free grade.

Every endpoint is attainable in the independent-record model. In general repeated references to the same flagged call could give outer bounds. Here no selected call on the repeated records is marked. For tied C use the greatest G, then the smallest q and the smallest cut. At record level use the greatest G then the smallest triple in lexicographic order. Each endpoint comes with its own witness. Per-panel adverse choices need not agree.

## Reading the output

The keys `match` and `miss` contain stratum sizes, original masses, counts of records with a marked reading and conditional means. The values in `by_rate` show the original-grade contrast at zero, the photo miss mass and the document miss mass. In `interval`, the blocks `recorded`, `flags`, `scale` and `joint` give exact signed extrema and attaining rates, cuts, G and R. The document rate is about 15.296% because the records carry component weights.

Among 3,024 agreements on photos, Z retains 328 of 389 improvements. Hard gains nothing over O on the 108 disagreements before loss subtraction. The corresponding 7B overlap is 7.35% among 708 page agreements. The 7B contrast stays on opposite sides of zero throughout the specified interval, including when both grades and scales vary. The original weights within strata matter. For the smaller reader, merely changing the scale after dropping disagreements can give a positive contrast at 32/33. This analysis supplies no sampling coverage, causal estimate of preview quality, or basis to equate photograph and document tasks.
