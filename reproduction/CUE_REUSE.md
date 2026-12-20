# Receipt cues and a second instruction

A receipt question names an item and directs the reader to the receipt with or without it. In form W, the other clause explicitly excludes the alternative. The two polarities swap two token positions while keeping the token multiset fixed. These are **constructed instructions** on 186 selected pairs from the CORD training split. Each pair supplies two display orders, two items and two polarities. Two pairs have equal parsed totals. All 1,488 requests remain. The images already feature in the receipt analyses. Nothing in this comparison estimates the natural frequency of these instructions.

## Three ways to form a pair

Given the four texts in a display, parse each item and the polarity of its first clause. Lexical (L) pairs the same item and opposite polarities. Cross (C) pairs different items and opposite polarities. Same (T) pairs different items and equal polarities. These three matchings exhaust the possibilities. The scoring program repeats the parse on all 24 permutations of the four texts. It checks the actual user token arrays, the two exchanged positions, the RI priority arrays and the resulting memberships before comparing with the designated source.

Each request serves as the first question with probability one half. The reader always receives the current question. Only C groups questions about the same receipt. That relation is built into the stimuli. The selector sees two image representations and the quoted item. It averages the log probability of the item under a fixed naming instruction on each receipt separately. A positive request takes the larger score and a negative request the smaller. The first displayed image wins a tie.

The long selector uses the 48 highest saliency positions on each receipt, the short selector 24. Tied saliency favors the lower local index. SG keeps 192 positions on each receipt. It puts saliency on the selected side and spatial coverage on the other. Hard keeps the 384 positions of one receipt. Independent SS, GG and RR keep 192 per side using saliency, spatial coverage and the adapted RI equations. Pool uses a single RI ranking over both receipts. All actions use the stored W answers with original position indices, image markers and order. One 3B selector supplies the decisions for both Qwen readers.

| Rule | Selector positions per pair | Reader positions | Total |
|---|---:|---:|---:|
| Share the long choice | 96 | 768 | 864 |
| Reinterpret the first scores or flip for a complementary cue | 96 | 768 | 864 |
| Fresh short decisions | 96 | 768 | 864 |
| Independent long decisions P or their opposites Q | 192 | 768 | 960 |
| SS, GG, RR or Pool | 0 | 768 | 768 |

The visual charge counts each visual embedding processed by the language decoder. The reader uses fresh full prefill for its retained subset on every question. The analysis also reports selector template and cue tokens, reader text and generated lengths. The charge excludes feature extraction, saliency, sorting and storage. Long and short scores are computed once per item and order for offline evaluation. An independent policy pays for its own preview on each request, including repeated items.

## Algebra and interpretation

The observed long selector never ties. For complementary instructions the choices are therefore opposite. With equal probability for each supplier, L has score (P + Q)/2. Within a display, if the two positive choices differ then C equals P and T equals L. If they agree then C equals L and T equals P. In either case C + T = P + L on each request.

When Cross partners disagree, exactly one makes a selection error against the constructed source. Across two requests in such a pair the absolute difference between the sum under C and that under P is at most one for grades in [0,1]. The mean gap therefore cannot exceed the 16 observed selection errors divided by 1,488. A close C and P comparison is partly structural.

The second question can instead apply its own polarity to the saved scores if the item matches. This recovers P on L. A simple flip on a polarity change for the same item agrees off ties. Neither control changes C or T. These rules use only information available when the second question arrives. A pairing gap for the shared choice alone cannot establish that reusing the evidence is harmful.

## Reproduction

From this directory, run `python -m analysis.cue_reuse` to read the anonymous action table and the original W grades. The 64 contrasts join both readers, both menus and all six fixed competitors in one family. The primary grade is parsed amount accuracy. The second family uses trimmed case-insensitive exact agreement. Bootstrap complete pairs 10,000 times with seed 261290. Use the 95th percentile of the largest absolute centered deviation divided by its bootstrap standard deviation. A standard deviation at most 1e−12 is descriptive. A reversal requires simultaneous C above L and above the given rival, with L below the same rival. The strongest fixed comparison requires C above all rivals, C above L and L below at least one. Also evaluate that rule on the two short competitors alone.

Separately, each tied or capped emission may receive any grade in [0,1]. Ties mean equal recorded top logits at any generated step. Capped answers have no end token at the limit of 24. Combine all coefficients on the same physical emission before taking extrema. The reported adverse ranges are bounds for this sample. A different independently executed batch row retains its own uncertainty even if it produces the same string.

To reconstruct the grades after obtaining the pinned inputs, use the job runner for `ritrain3` and `ritrain7` with their development dependencies. For the cue selector use the development command below before launching the larger job. The selector uses the default SDPA dispatch. The exact attention kernel depends on the environment. The runner limits development to 540 seconds and the main cue job to 2,700 seconds. It applies the 3.6-second cue-display gate between them, including long replay in the timed path. Allow for loading and staging separately within the extra hour. Use the direct execution records for both W orientations and preserve the two-row whole-receipt batch and fourteen-row mask batch. Then run

```sh
python -m rerun.jobs cpsm3 --work work --run
python -m rerun.cue_scores work cpsm3
python -m rerun.jobs cptrain3 --work work --run
python -m rerun.cue_scores work cptrain3
python -m rerun.ri ritrain3 ritrain7 --work work --require-identical
python -m rerun.cue_join --work work --require-identical
```

The raw join recomputes both grade conventions and the target identity after constructing the text-only matching. The saved anonymous table contains no quoted item, answer string or image. Results describe these prompts, readers and budgets. Rerunning with a different batch shape, numerical backend or model revision can change answers.
