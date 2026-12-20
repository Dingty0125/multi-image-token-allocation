# Sensitivity to how the visual encoder batches the images

The first spatial receipt development job (`zxcsm3`) stopped on the strict comparison between stock joint image features and the separately encoded bank. The original recipe remains available to reproduce that failure. It is not a prerequisite for successful runs. `ezsm3` and `ezsm7` are post-failure development checks. Neither changes the old visual threshold. They distinguish whether the manual uncompressed reader reproduces the stock input when both use joint encoding from how much separate and joint inputs differ.

Use the [local rerun setup](RERUN.md). Print the plan, run the development jobs individually with cached inputs using the explicit execution switch there, then check both results offline.

```sh
python -m rerun.jobs ezsm3 ezsm7
python -m rerun.encoding ezsm3 ezsm7
```

Each development run checks the first pair in the same development inventory in both orders with four questions per order. For joint inputs require exact stock visual inputs and generated IDs, visual cosine above 0.999 and first-step logit cosine above 0.99. Each separate image must agree exactly with uninstrumented independent encoding and with the archive. Saliency masks and separate predictions must reproduce the archived four prediction fields at the two endpoints. For both layouts require exact reversal of the intervention batch and a direct first-step logit cosine above 0.99 on all native unweighted controls. Inspect disagreements in text, numerical value, sequence length and both grade rules. These comparisons concern one pair. They do not estimate error rates for the corpus.

The full comparison uses the 186 pairs with 1,488 requests. It holds image order, prompt, 3B preview, masks, coefficients and reader fixed within each pair of layouts. The reader of each size uses its own original saliency for the masks. The 3B reader also has a spatial priority. The separate split outputs come from the earlier saliency runs and the [spatial run](GEOMETRIC.md). The new runs use the same split schedule on jointly encoded features. Math SDPA is used for split-prefix inference. The full and one-source controls leave kernel selection to the ordinary model. The one-source control keeps the prompt with both image markers and retains all 384 sites of one image.

Print the full plan below, then execute it under the same setup. Grade all source and comparison records with the listed commands. Add `--require-identical` to the three grading commands to compare with supplied tables. The comparison command checks those tables against one another before calculating its estimates.

```sh
python -m rerun.jobs eztrain3 eztrain7
python -m rerun.receipt_rates rktrain3 rktrain7
python -m rerun.geometric zxtrain3
python -m rerun.encoding eztrain3 eztrain7
python -m analysis.encoding --graded work/graded
python -m analysis.encoding --json
```

There are 21 split responses and three direct controls per setting. The three direct controls are shared between the 3B priorities. The old separate saliency archive includes the first margin, string, generated length and cap flag. It lacks stepwise IDs. The first-token and full-sequence changes for that comparison are null, with a known count of zero. This is different from observing zero changes. Displayed score changes are paired on individual requests. No selection uses a reference answer.

For each of parsed and literal scoring, the family contains three settings times three comparisons (separate, joint and joint minus separate) times five quantities. These are M minus C at low fixed and high, the high minus low fixed change, low native and its change to high. We resample complete pairs, taking the maximum absolute standardized deviation across 45 columns in 10,000 draws with seed 261245. The sign sensitivity shares 99,999 random signs per pair across the family, with an extra observed arrangement, seed 261246 and Holm adjustment. Constant columns are descriptive. The primary decision requires simultaneous support for negative low fixed, positive high and positive change in both layouts. Missing support for a difference between layouts cannot certify equivalence.

