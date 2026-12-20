# Equal page counts on original questions

An answer policy can select a page even if both pages contribute exactly the same number of tokens. This test changes how locations are ranked within each page. It uses 834 original two-page MP-DocVQA questions in 184 galleries. Average within each of 173 connected components, then across components. The questions and their order are unchanged. The 3B preview and reader follow the [single-request study](PREVIEW.md). Neither model sees the annotated page, the answers or OCR boxes. The comparison keeps the 154 preview disagreements with the annotated page.

## Actions

S ranks sites by decreasing feature score and G uses the [spatial rule](GEOMETRIC.md) on a 32 by 24 grid. Ties use increasing site index. Selection affects the set of retained embeddings. All reads keep causal order and original positions. Each uses a single unweighted call with standard SDPA and up to 32 generated tokens. Page features are encoded separately. The full development control additionally checks exact reproduction of stock generation with the stock paired vision call.

The selector scores the question on 96 S sites from each page and picks the larger score, choosing the first page at equality. SG uses S on the predicted page and G on the other. GS reverses the assignment. Generate both possibilities unconditionally in displayed order. Their fixed use, independent of the selector, gives the page-one and page-two references. SS and GG also require no preview. O uses S on both sides and gives seven times as many sites to the chosen page. Paid uses SS without the selector and spends its full allowance on reading.

| Read width | Balanced sites per page | O predicted / other | Paid sites per page | Total with preview |
|---:|---:|---:|---:|---:|
| 768 | 384 | 672 / 96 | 480 | 960 |
| 192 | 96 | 168 / 24 | 192 | 384 |

Each question has six single reads per width, including both fixed assignments. The 10,008 answer calls exclude previews and development checks. Charge each post-merge visual position each time it enters the decoder. Only O, the predicted assignments and Paid have equal charges at the same row of this table. These counts alone cannot predict latency. Check three overlaps against the prior ordinary run, including the direction of any changes in grades. They are SS at 768, Paid at 192 and O at 192.

## Inference and sensitivity

The default string rule in the [dataset authors’ evaluator](https://github.com/rubenpt91/MP-DocVQA-Framework/blob/master/metrics.py) lowercases and trims each string. It assigns zero to an empty prediction and to the literal `none`, even when the latter appears among the references. Both grades use this convention. For other predictions, ANLS keeps the largest similarity at or above 0.5 across references. Each similarity is one minus Levenshtein distance divided by the longer string length. Exact agreement requires equality to a reference.

Of the 10,008 answers, 267 have tied top logits at the first step. Of 23 sequences with 32 generated tokens, two stop normally on token 32 and 21 exhaust the allowance without a stop token. Three of these 21 also have a first-step tie. The union contains 285 answers. Among 25 predictions of `none`, 18 would gain ANLS credit and 16 exact credit if scored as ordinary text. This brings the lower bound of the low-width SG minus GS ANLS interval just above zero. The primary lower bound stays below zero. See the [regrading and within-document controls](GALLERY.md).

Each grade has one family of 15 contrasts. Compare SG against GS, SS, GG, the two fixed display assignments, Paid and O at each width. Add the high-minus-low change in SG minus GS. Use the maximum absolute standardized deviation over 10,000 common component bootstrap draws with seed 261310. Report constant effects descriptively. The flags under `by_width` indicate positive simultaneous lower limits for the requested comparisons. A false flag leaves the sign open until the interval is inspected.

The gallery diagnostic subtracts the expected grade for a uniform shuffle of the choices within each gallery, holding its number of first-page choices fixed. A gallery with a constant choice contributes zero. This descriptive baseline preserves the component weights. Also report the separate contributions from hits and misses, bounds allowing arbitrary grades for tied first steps and length caps, and sensitivity to all eight choices of one representative for each of three repeated inputs. The bounds share an uncertain grade only for identical inputs with identical traces.

## Commands

To use fresh outputs, complete [preview regrading](PREVIEW.md) through `rerun.align_preview` first. That step needs both archived width controls even though this follow-up uses only the 3B model. The job planner prints commands unless `--run` is supplied. Verify all 12 development reads, stock agreement and all three prior overlaps before starting the evaluation.

```sh
python -m rerun.jobs dmsm3
python -m rerun.document_mix dmsm3 --work work
python -m rerun.jobs dmeval3
python -m rerun.document_mix dmeval3 --work work
python -m analysis.document_mix --data work/graded
python -m unittest discover -s tests -p test_document_mix.py
```

For the archived scores, run `python -m analysis.document_mix` when `data/document_mix/dmeval3.json.gz` is present. The analysis checks input order against the preview, execution and repetition archives and rebuilds the full component-weighted summary.
