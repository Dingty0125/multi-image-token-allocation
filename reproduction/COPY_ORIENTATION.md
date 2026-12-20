# How much does the choice of repeated image matter?

This retrospective comparison uses both orientations of the U copy in [run III](HISTORIES.md). Reproduce the counts with the analysis dependencies from [the main guide](README.md).

```sh
python -m unittest discover -s tests -p 'test_copy_orientation.py'
python -m analysis.copy_orientation
```

B retains K/2 original features per receipt and assigns each image a total of 192. Keep all positions, marker inputs and multipliers. In one image keep only its top K/8 feature vectors as sources, making three more copies of each in that same image at the other K/2−K/8 positions. Order those destinations and the source positions separately in raster order. Assign three consecutive destinations to each source. The other receipt retains K/2 original sources. Both choices use 5K/8 distinct source indices in total and require a new prefix. Counts of source indices are independent of whether any vectors have equal values.

In `selected`, the image predicted by the 3B preview keeps all K/2 sources. In `opposite` that image receives the copies. The comparison is selected minus opposite on the same requests. Positive values favor preserving the predicted image. `selected_only` and `opposite_only` count correct answers exclusive to one side. `lo` and `hi` allow either grade for each tied or capped call using the convention in [the response report](RESPONSES.md). The balanced answer is identical across orientations and cancels in the difference. Its flags cannot change this range.

The separate comparisons to B measure how much of the gap comes from improving on B and how much from losing to B. Use these to avoid treating an intentionally reversed comparison as a gain over an unmodified reader. Every full or lexical subset result also has a breakdown by the two display orders and the four fixed prompt roles. The breakdowns overlap. There is no selection on corrections and no claim of independent replication. Which image is copied changes the identity and location of the vectors as well as later states, so it cannot identify a unique mechanism.
