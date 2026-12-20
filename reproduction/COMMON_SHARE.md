# A common rule for the total probability of visual keys

The [retention experiment](RATES.md) holds the sum of the nominal weights fixed while changing the number of retained visual positions. Softmax still allows the image keys to win more or less probability against the text. This control asks whether the comparison between **M** and **C** can reverse across widths when both widths and both arms use the same rule for that total probability.

## Intervention

Each source contributes 384 positions before selection. Use the original 3B preview decisions and both display orders. Read either 96 or 384 visual positions in total. In M the counts split evenly and the nominal sums split 336 to 48. In C the counts split 7 to 1 and both nominal sums equal 192. Each retained key gets its source sum divided by the number of retained keys on that side. The prefix is physically compact and retains the original rotary coordinates.

At each head, layer and live query from the first question token, split all allowed keys into visual keys V and the complementary set T. T includes separators, other prompt text and available generated tokens. The receiver uses its own masked logits, with the prescribed log weights, to compute the two conditional softmax distributions. Let p be the total probability of V. The result is the sum of the conditional visual readout times p and the conditional nonvisual readout times 1 − p.

* In ordinary decoding p comes from this receiver's own two log sums.
* Under **low** or **high**, a paired copy of the balanced arm B supplies p. Use the same reference width, respectively 96 or 384, throughout the four-way comparison. The balanced source sums are 192 and 192. The reference retains the receiver's text prompt and follows its generated history. It computes ordinary attention in every layer. Only the two group probabilities cross into the receiver.

The receiver chooses the next token and sends that token to its reference. Reference predictions never supply the continuation. Identical histories share a common reference function. Once receivers generate different tokens the reference probabilities can also differ. In particular this design does not clamp a single constant through decoding. It allows a causal test with visual information in the transferred scalar. It leaves prefix computation and the receiver's relative weights within each group untouched by the transfer, with all subsequent hidden states free to respond. No unique mediation effect follows from this experiment.

## Execution and checks

Use the [single-GPU prerequisites](RERUN.md) for receipts and the 3B checkpoint. Printing the plans requires no GPU.

~~~sh
python -m rerun.jobs vfsm3 vftrain3
python -m rerun.jobs vfsm3 --run
python -m rerun.common_share vfsm3
python -m analysis.common_share vfsm3
~~~

The last command reads the archived development grades. The new local grades are in `work/graded/common`. Check the first development case for unpadded comparisons, padding with nonzero dummy values, FP64 references, a batch permutation and ordinary SDPA. These records distinguish checking a formula on the same logits from a change of token after repeated casts and greedy decisions. On the recorded development prompt, unpadded teacher forcing agreed on all 32 first decisions and 213 of 214 decisions in total. The difference was at step five of the unselected high-width M orientation. Of 112 historical development replays five decoded strings and one normalized grade changed. This one pair gives no sampling interval.

For a full rerun, check [the receipt parent](RERUN.md) and the development diagnostics first. Keep all 186 pairs, including the two with equal parsed totals. The 3B route misses 16 of 1,488 requests on the archived parent. Each request has 14 ordinary outputs, 16 receivers and two balanced identity checks. It also has 18 paired reference trajectories. This yields 47,616 graded outputs, 26,784 reference histories and 20,832 historical comparisons. Only the original preview direction is used to evaluate M and C. All other directions remain in the audit.

~~~sh
python -m rerun.jobs vftrain3 --run
python -m rerun.common_share vftrain3
python - <<'PY'
from pathlib import Path
from analysis.common_share import read, report
out = report(read(Path('work/graded/common/vftrain3.json.gz')))
for metric in ('primary', 'literal'):
    print(metric, out[metric]['joint']['verdict'])
    print(out[metric]['joint']['scores'])
PY
~~~

Assert equality of each identity and its balanced trajectory. Check that every masked key gets zero probability, the two target masses and the row sum hold to 0.000005, and ordinary probabilities match a direct FP32 softmax within 0.00005. Prefix lengths vary physically. Only the suffix uses masked storage padding. Attention for the suffix uses explicit FP32 arithmetic with results returned to the checkpoint dtype. The additional cache copies and computation make this an expensive diagnostic.

## Reading the archive

For any available key in `data/common`, run `python -m analysis.common_share KEY --full`. Each row stores six binary outcomes per action, token equality codes local to each request and step, and four summaries for prefill and every live decision. In order these summaries give the original visual probability, realized visual probability, mean absolute change and conditional probability of the first image among visual keys. Equality codes can compare sequences within a request. They cannot recover the decoded text.

Within each policy, compare the two M minus C gaps and the high minus low change. Compare each transferred change with the ordinary change. The eleven contrasts use 10,000 whole-pair resamples with seed 261218, keeping all prompts and orders together. The exact pair sign flips with Holm adjustment are a separate sensitivity analysis. Read `verdict` for each policy. Support requires the simultaneous interval to lie below zero at low width and above zero at high width and for the change. Missing limits are unresolved. Distinct significance decisions alone do not establish that policies differ.

The full output separates disagreement across the four arms from changes relative to ordinary execution. It identifies matched histories until the first disagreement and reports subsequent steps separately. The grade bounds reassign capped outputs, then also first-step ties or any-step ties, using one grade per shared action. These are sample sensitivity bounds. They carry no resampling uncertainty.
