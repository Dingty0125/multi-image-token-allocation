# Identical visible sites can give different answers

Run the following from this directory with Python 3.11 or 3.12. No model, network connection or additional package is needed. [The example](controls/history_example.py) uses exact fractions. [The full-sequence test](tests/test_history_example.py) independently computes both layers over the full sequence for masking and fresh prefill. [The crossed-cache test](tests/test_history_cross.py) separately recomputes mixed origins and tests every prefix site with a nonzero value.

~~~sh
python -S controls/history_example.py
python -S -m unittest discover -s tests -p test_history_example.py
python -S -m unittest discover -s tests -p test_history_cross.py
~~~

## Decoder

Each scalar layer adds a causal attention average of its incoming states, including self. All base logits are zero. Delimit the two images with one start and one end marker each. Display the predicted image first. U retains four visual sites on each image. V keeps seven and one. Each list starts with the first site of its image and follows raster order. Sites two through four of the second image start at one. Every other input starts at zero.

The 12 positions preceding the question attend causally with unit coefficients. In both layers a single question token can read only the five common visual sites, the four markers and itself. Its assigned image sums are either (4, 4) or (7, 1). Divide a sum among that image's visible positions. The question and markers have unit coefficients. Each visible prefix contributes a stored scalar value per layer.

## Arithmetic

All visible values entering layer one are zero. No shared visual position follows any of the three ones. The only visible position that can receive a one during prefill is the final marker. It enters layer two with value 3/12 under U and zero under V. For either sum choice the question's denominator is 8 + 4 + 1. A threshold at 1/104 distinguishes its two outputs.

| Visual values | Marker values | Question after layer one | After layer two |
|---|---|---:|---:|
| U | U | 0 | 1/52 |
| U | V | 0 | 0 |
| V | U | 0 | 1/52 |
| V | V | 0 | 0 |
| Fresh common positions | Fresh common positions | 0 | 0 |

For a particular prefill, masking the extras at every question step and gathering the visible states reproduce each other here. Recomputing the prefix on the visible sites alone loses the information in U's final marker. Revealing the hidden extras to the question changes even the first layer in U.

The [checkpoint experiment](HISTORIES.md) swaps all three potentially changing marker columns together and uses a finite-precision decoder. This construction establishes a possibility in a two-layer system with no learned parameters. It supplies no observation about individual markers in the checkpoint.
