# Which questions share a page choice?

A frozen 3B selector uses the depicted pages and a question to choose a single slot. A frozen reader answers each actual question in a fresh call. This experiment changes which question supplies that slot. It has two natural panels and a controlled change to the co-occurrence of requests.

## Three input populations

We form connected components of the MP-DocVQA validation records using document identifiers, page identifiers and exact image bytes. Any shared identity or path of shared identities joins two records. A gallery is an ordered list of page images. An input is one gallery and one exact question byte string. For repeated inputs we score the same physical answer against each original record's references, then average credits once per input.

| Panel | Components or pairs | Ordered galleries | Records | Distinct inputs | Eligible galleries | Eligible inputs |
|---|---:|---:|---:|---:|---:|---:|
| Original two pages | 173 | 184 | 834 | 831 | 166 | 813 |
| Original three pages | 80 | 80 | 346 | 344 | 70 | 334 |
| Constructed two-source displays | 119 | 238 | 952 | 952 | 238 | 952 |

The 927 components split first by whether they contain a 4–20 page record (396), then whether any record has two pages (173 more), then three pages (80 more). Of 278 components with only single-page records, 238 have exactly one page image and at least two distinct question strings. Choose two questions from each by fixed hash order. Pair components consecutively in another fixed hash order. Both page orders keep the same four questions, two from each source. The constructed panel has 476 questions before displaying both orders. We grade against the original single-page references. A second page could support an alternative answer, so the resulting scores quantify agreement with the source references. No official benchmark score is defined for this construction.

The [cohort builder](rerun/programs/window_design.py) projects the index to identity and length fields before grouping. The source used to construct paired arrivals is known offline. Neither a page annotation nor an answer string enters the likelihood or reader function. The original [MP-DocVQA](https://arxiv.org/pdf/2212.05935#page=3) questions were extended from single pages to multipage contexts. Readers should distinguish the original ordered questions from our uniform ordering experiment.

## Fixed calls

**Selector.** Qwen2.5-VL-3B evaluates mean question-token log likelihood given each preview of the current pages and the fixed instruction in [mp_design.py](rerun/programs/mp_design.py). A tie goes to the earliest slot. Long and short keep 384 and 192 positions in total, divided equally among pages. Recompute the prediction from each score vector. There is one shared selector across all three readers.

**Readers.** At 384 retained positions, `ratio` gives the chosen page 336 and divides 48 evenly over the remaining pages. `one` gives it all 384. Template markers remain in the prompt even for pages with no retained positions. Within a page, Qwen2.5-VL-3B and 7B use their native saliency orders over 768 positions. SmolVLM2 uses a fixed spatial order over 405 positions. Reader-specific retention fractions therefore differ. We collect both menus on every orientation, including those a selector never chooses. Pairs include balanced 384, 576, 768 and a dense read. Original triples add balanced 480 and additional widths for exactly distributing one extra preview's budget. Original two-page scores use the [balanced expansion study](BALANCED.md) and its historical short choices. Every reader sees the current question. No response, previous question or decoder state is appended.

**External questions.** For each natural gallery we score 32 fixed long-document development questions, using only the current pages. No donor image enters a prompt. The primary external control integrates a single uniform choice over the fixed prompts. The 32 calls needed to evaluate this expectation and the more expensive plurality rule are counted separately. Donor 27 (zero-based) shares exact question bytes with a three-page input. The 31-prompt sensitivity omits that donor on both panels. The reader always answers its own question. Comparisons with this selected distribution of unrelated-source questions can reflect topic, phrasing and length.

## Estimands

### Original galleries

For input i let g(i,a) be its mean grade after favoring slot a. Let h(i) be the long choice. C averages g(i,h(i)). O replaces h(i) by h(j) for a uniformly selected different input j in the gallery. Z averages all slots equally. U replaces h(i) by the chosen slot of one uniformly selected external question.

The gain relative to a uniform slot obeys

    T = C − Z = (U − Z) + (O − U) + (C − O) = A + D + Q.
    R = O − Z = A + D.

All three differences are signed. We require positive simultaneous lower limits on T and R−Q to conclude that the other question retains a majority of the gain over Z. For the separate external reference both C−U and D−Q must have positive lower limits. D alone tests whether using a different question from the gallery improves on the specified external distribution. No ratios with a potentially vanishing denominator are needed.

Share draws the first of n distinct inputs uniformly, computes its long choice once and uses that slot on all n requests. Its expected grade is (C + (n−1)O)/n within each eligible gallery. On triples the charge is 384(n+1). To divide the extra budget evenly, write 128 = qn+r with 0 ≤ r < n. Increase each page by q+1 positions for r requests, by q for the rest. Integrate the random order. The fixed width list P and request-specific width list F can use increments in {0,32,64,128} and the actual increments of this spread rule. Each list has a total per-page increment at most 128. P maximizes the expected grade before the permutation, F can assign widths after seeing question-specific grades. Both are finite hindsight bounds. Their exact-spend versions are separate. The policy family also includes a single widened request, two widened requests, balanced 768 for all and a new long choice for each question. The last two spend 768n.

### Constructed arrivals

For questions a,b from the first source and c,d from the second, use ab|cd or one of ac|bd and ad|bc. In each two-question window, the fairly chosen first request supplies one long choice. Each request has probability one half of supplying a preview under all three partitions. Every partition costs 2,304 visual appearances per display with the same expected selector text. S uses the other same-source choice, X averages the two opposite-source choices.

    H = (C + S)/2
    M = (C + X)/2
    H − M = (S − X)/2

H is the homogeneous partition and M averages the two mixed partitions. Controls spend the same 1,152 appearances per pair. Balanced reads 576 per question. Short uses a fresh 192-position selection and a 384-position read on each. Widen randomly gives one question 768 positions and the other 384, both balanced. Discard keeps the first answer and uses the 384-position balanced read for the second. Discard is descriptive. Visual charges count decoder inputs on each pass. They exclude the vision encoder, selector and reader text, and generation. Report their separate ledgers and avoid equating nominal charges to latency or KV memory.

A reversal against an individual control B requires simultaneous lower limits above zero for H−M and H−B and an upper limit below zero for M−B, in one cell. A reversal against the best fixed alternative additionally requires H to beat all three controls and M to lose to at least one. A linear mixture uses the same probability of homogeneous arrivals independently of difficulty.

## Inference and recovery

One uniform component draw gives a natural gallery mass proportional to its distinct inputs within that component. Condition on galleries with at least two questions after weighting. Both constructed displays travel together with total mass one. All estimators integrate question order. Use 10,000 common draws within each cohort, resampling 173, 80 or 119 intact units and recalculating the eligible denominator. Each cell is one reader and one of the two oriented menus.

| Analysis | Comparisons | Seed |
|---|---:|---:|
| Two-page exchange | 48 | 261279 |
| Three-page exchange | 48 | 261280 |
| Three-page policies | 42 | 261280 |
| Constructed pairs | 60 | 261281 |

Each family and grade convention has its own 95% simultaneous intervals from the centered maximum absolute bootstrap deviation divided by each column's bootstrap standard deviation. A column with standard deviation at most 1e−12 gets no interval decision. The primary grade is the [dataset evaluator](https://github.com/rubenpt91/MP-DocVQA-Framework/blob/master/metrics.py) ANLS with a similarity of exactly 0.5 included. Also reconstruct exact agreement and the alternative literal treatment of the reserved prediction `none`. Sample sensitivity frees each true cap or first-step top-logit tie, then each true cap or any-step tie. A generated stop at step 32 ends normally. Repeated uses of the same physical answer share their unknown value. These bounds address answer changes for fixed choices. They are separate from resampling intervals.

From this directory with NumPy, write a fresh output file for each full reconstruction.

~~~sh
python -m unittest discover -s tests -p 'test_arrival*.py'
python -m analysis.arrival_inputs double --out two.json
python -m analysis.arrival_inputs triple --out three.json
python -m analysis.arrival_inputs window --out paired.json
~~~

The outputs store all scores as fractions. Use `panels.default.score` for the primary results, `eligible` for levels, and the tables `exchange`, `policies` or `pairing` for simultaneous comparisons and decisions. The `totals` arrays contain per-unit weighted numerators, and `group_mass` contains the corresponding denominators. Summing the former and dividing by the sum of the latter reproduces a point estimate. Paired displays also have separate raw estimates under `by_display`.

For new inference, prepare the pages and three checkpoints as in [the inference guide](RERUN.md). Work in an empty private run directory. Review the jobs first, enabling execution with `--run` on the job commands only. Verify the development jobs before the corresponding full jobs. Examine any changed dense generation separately from stock agreement on joint features. The checks cover the particular development inputs. A hardware or software change may alter a discrete answer.

~~~sh
python -m rerun.jobs aodsm3 aotsm3 aowsm3 artsm3 artsm7 artsms arwsm3 arwsm7 arwsms
python -m rerun.arrival aodsm3 aotsm3 aowsm3 artsm3 artsm7 artsms arwsm3 arwsm7 arwsms
python -m rerun.jobs aodeval3 aoteval3 aoweval3 arteval3 arteval7 artevals arweval3 arweval7 arwevals
python -m rerun.arrival aodeval3 aoteval3 aoweval3
python -m rerun.arrival arteval3 arteval7 artevals arweval3 arweval7 arwevals
python -m analysis.arrival_inputs triple --data work/graded --out rebuilt-three.json
python -m analysis.arrival_inputs window --data work/graded --out rebuilt-pairs.json
~~~

The two-page extension additionally needs the [balanced expansion](BALANCED.md) and the earlier [aligned question records](QUESTION_MATCHING.md) in that same directory. Then run `python -m analysis.arrival_inputs double --data work/graded --out rebuilt-two.json`. Grade files are immutable. The selector files store the zero-based slots, score vectors, text counts and anonymized grouping information. Reader files store reference-specific grades and execution diagnostics, joined by selector and cohort digests. Raw text, identifiers, predictions and checkpoint files stay in the run directory.

## A common probability for the constructed requests

Use `python -m analysis.common_pairing` on the included anonymous grades, or add `--data work/graded` for a new run. This is a post hoc scenario. On every case let the same probability p choose the same-source pairing. Otherwise choose each mixed pairing with probability (1−p)/2. Each member of a pair supplies the decision with probability one half. Every pair charges 1,152 fresh visual positions.

For H and M let h and m be their respective differences from two independent short previews. The difference for this mixture is ph + (1−p)m. The same linear combination of the simultaneous lower and upper endpoints bounds it for every p in [0,1] whenever the registered family covers both endpoints. The separate any-step and first-step grade ranges combine analogously and can be conservative. The empirical break-even probability solves the point equation inside the probability interval. It has no separate confidence guarantee. The illustrative p = 0.7 was chosen after inspecting the scores. This calculation does not describe an assignment by case, a traffic estimate or the [rule based on question text](QUESTION_GROUPING.md).
