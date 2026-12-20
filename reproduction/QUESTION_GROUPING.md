# Grouping by the words of the pending questions

Suppose four different questions for a display are waiting to be answered. A choice of retained image positions will serve two requests. Can a rule that sees just those questions change answer quality? The rule here uses no reference, source identity, page annotation, image, predicted choice or model call to form a pair. It does require a batch of questions on the same displayed pages. It cannot rearrange requests that have yet to arrive.

## Schedule

Start with the [same ordered displays and distinct question inputs](ARRIVALS.md). Separate inputs count separately even if their normalized forms coincide. Form sets of overlapping character trigrams of casefolded question text. A maximal run of non-alphanumeric characters becomes one space. Strip both ends. A nonempty string shorter than three contributes its whole string. An empty string has no grams. Use intersection divided by union, setting the empty union to zero.

Uniformly shuffle the n inputs and partition them into blocks of four followed by a pair if possible and a singleton if needed. Each complete block admits three pairings. Near maximizes the sum of the two similarities and Far minimizes it. Break ties uniformly. Uniform picks any one of the three with equal probability. Keep the same pairing across both display orders of a constructed case. Each paired request is first with probability one half. The first request supplies a long-preview choice in the basic analysis. A singleton gets an independent short preview. No response annotation enters this procedure. A drawn block requires six similarities, and no new image encoding or model run for grouping.

[Exact replay](analysis/question_groups.py) integrates over permutations. There are floor(n/4) full blocks, each equally likely to contain any four specified indices. Multiply each conditional pairing probability in that four-set by floor(n/4) divided by the number of four-subsets. Sum the mass of every edge. If n leaves two or three indices after the complete blocks, add one divided by the number of pairs to each edge. Let P be the symmetric matrix of the resulting partner probabilities. Each row sums to 1−s where s=(n mod 2)/n. In the Uniform law every off-diagonal entry equals (1−s)/(n−1) for n>1. If n<4 all three laws agree.

Given selected pages h for long and u for short, the page distribution for recipient i is

    s e(u_i) + [(1−s)e(h_i) + sum_j P_ij e(h_j)] / 2.

Here e is a page indicator. Summing over recipients gives the same expected page histogram for every law. The recipient distribution can still change. The identical index weights apply to rankings or masks when different requests choose the same page but different retained positions. The changes in distributions are measured as half their L1 distance. A fixed matching may have a different realized page histogram depending on which question is first.

## Comparisons and scope

[Primary analysis](analysis/text_effect.py) preserves all eligible question and document weights from the [paired comparison](PAIRING.md). The two original panels include 813 and 334 distinct ordered requests on repeated displays. The 119 constructed cases have two display orders and 952 ordered requests. Repeated reference records are averaged within the input. Both orders stay together. The source labels on a constructed case define H, M1 and M2 after pairing. Retaining one long preview and two fresh reads costs 1,152 decoder visual input positions for each pair. A singleton costs 576. The use of a selector depends on the answering policy. There is no additional selector run for forming pairs.

For a constructed case let the expected grades under the three matchings be H, M1 and M2. Let a, b and c be the differences between two laws in their probabilities of these matchings. Then a+b+c=0 and the difference in mean grades is

    a [H − (M1+M2)/2] + (b−c)(M1−M2)/2.

Compute both products within each case. Replacing a product by a product of averages would discard its covariance.

[Secondary checks](analysis/text_transfer.py) on the same 119 cases use nine more response functions. The [location study](LOCATIONS.md) contributes two readers each with E, R10 and R11. E borrows only the ranking at equal quotas. R10 borrows only the page decision and R11 borrows both. E costs 1,536 visual positions for four questions. R10 and R11 cost 2,304. [Joint cache](SESSIONS.md) uses each of two fixed menus. The [isolated bank](PAGE_BANK.md) uses a fresh choice on the first request only and reuses it for the second, as in Hb and Mb. A new choice on every request is invariant to partners. Each cached policy costs 768 visual positions per pair. Different readers, computation and histories are separate response functions. Transfer reuses question strings and images and cannot establish generalization to a new population.

The primary comparisons are Near minus Far and Near minus Uniform on default ANLS. Use 10,000 intact-unit bootstrap draws per panel, reweighting the eligible mass in every resample. The two-sided 95% cutoff is the linearly interpolated quantile of maximum absolute centered deviations divided by each contrast's bootstrap standard deviation. A standard deviation at or below 1e−12 supplies no decision. Preserve all coordinates. The original two-page, three-page and constructed analyses use PCG64 seeds 261286, 261287 and 261288 with twelve comparisons each. The nine additional responses use 261339 for one family of eighteen. Cross-panel differences are descriptive. Each simultaneous family is local to its stated scope.

Each answer call appears once per signed combination, even when multiple suppliers select the same input mask. Take the signed coefficient first. Then let the grade of each capped or first-token tied emission vary in [0,1], repeating with any-step ties. This produces two sample sensitivity ranges. The default and literal exact grades and literal ANLS are descriptive. Extra fields show the conditional result given at least four questions. Pairing by text may capture templates, shared content or both. This is an offline comparison of workloads. It does not measure queueing costs, observed user behavior or the superiority of sharing over making separate decisions.

## Replay

From the root of the reconstruction package, these commands use the anonymous inputs. Output filenames must be new.

```sh
python -m unittest discover -s tests -p 'test_question_groups.py'
python -m unittest discover -s tests -p 'test_text_effect.py'
python -m analysis.question_groups
python -m analysis.text_effect double --out text-two.json
python -m analysis.text_effect triple --out text-three.json
python -m analysis.text_effect window --out text-pairs.json
python -m analysis.text_effect transfer --out text-transfer.json
```

[Initial construction](rerun/question_text.py) reads the existing public validation index and projects only the question column from the verified shards. With the pinned index and PyArrow available, use `python -m rerun.question_text WORK counts.json.gz`, substituting the working directory used by the input pipeline. The index guards the identity and order of each observed string. The compressed payload consists of case numbers, order fingerprints and anonymous intersection and union counts. Match the uncompressed JSON digest, as compressed bytes can differ across libraries. There is no raw text in this file.
