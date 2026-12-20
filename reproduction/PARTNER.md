# Visual input shape and the other image

This post-hoc numerical check concerns the Qwen2.5-VL 3B visual encoder only. The motivating [layout comparison](ENCODING.md) varies the number of images processed together. The following test keeps two images in the same order of slots and replaces the partner. It never calls a text decoder. It cannot establish that a different partner or checkpoint will behave the same way.

## Procedure

Use the assets and offline workflow in the [rerun guide](RERUN.md). Print the development job plan below, then use the execution flag from that guide on a fresh directory with the prerequisites. Check the saved development pair before starting the 186-pair job. Its two orientations must agree in the earlier record. Check the setup time and the per-pair time reported in the device log. The study allows the extension only if setup for both runs plus 187 times the development block duration projects below 900 seconds, including a reserve for process overhead. The development block repeats the passes.

```sh
python -m rerun.jobs dupsm3
python -m rerun.partner dupsm3
```

Each pair has two images x and y, represented by 384 post-merge sites and 2,048 BF16 numbers per site. The input images are resized once by the original pipeline. Keep these pixels fixed. Use the default scaled dot product attention path on the same model and device configuration that produced the paired records. Confirm single-image and two-image feature bytes against the archived [layout](ENCODING.md) records. Keep x in slot 0 for (x,y) versus (x,x) and y in slot 1 for (x,y) versus (y,y). Compare both slots in each duplicated call. Also compare each single image with its matching slot in (x,y). Repeat the development single and paired calls and require exact replays. Report differences in the matched comparisons even if small. A failure of any parent replay is a separate integrity error.

Print the full plan, execute after the checks and regenerate summaries. The extra flag `--require-identical` on the grading command compares with the archived summary inputs when available.

```sh
python -m rerun.jobs duptrain3
python -m rerun.partner dupsm3 duptrain3
python -m analysis.partner
```

## Reading the output

Each of the three reported rows uses the same denominator of 372 original images for the training subset. A changed site has at least one different BF16 bit. A changed image has at least one such site. Each affected original pair is counted once. A signed zero can change bits with zero absolute difference. Cosines use double precision on nonzero vectors and may slightly exceed one due to rounding. The minimum is taken over all sites. Numerical overlap of vision outputs does not guarantee identical answers from text decoding. The observations in this check are the same images used in the earlier layout analysis. No independent sample or statistical comparison is implied.
