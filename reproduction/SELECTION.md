# Can we recover the allocations from scores alone?

With Python 3.11 or 3.12, run these commands here. They use the standard library, recorded preview values and assertions.

~~~sh
python -BS verify_selection.py
python -BS -m unittest discover -s tests -p test_preview_only.py
~~~

The first command projects the archives to six numeric arrays. It copies the [small selector](preview_only.py) to an empty temporary directory and runs a new Python process there in isolated mode with no supplied environment variables. Its only input from the archive is the numeric stream. To inspect exactly what the selector sees and does, use

~~~sh
mkdir -p work
python -BS verify_selection.py --scores > work/scores.txt
python -IBS preview_only.py < work/scores.txt > work/decisions.txt
~~~

The input omits references, target pages, IDs, correctness, model answers, prompt strings and per-request weights. The fields below identify the task and the interpretation of the numbers. The order still matters. Every cue corresponds to two visible questions, positive then negative.

| Field | Requests | Input and decision |
|---|---:|---|
| photos | 1,088 | Compare Yes minus No logits for each image. Choose the larger for presence and the smaller for absence. |
| test | 288 | Compare mean cue log probabilities for CORD test pairs, using the same polarities. |
| receipts | 1,488 | Apply that rule to the additional receipt pairs. |
| pages | 834 | Choose the larger mean question log probability for a two-page document. |
| long | 1,918 | For each question choose the two largest mean question log probabilities in the full MP scan. |
| external | 475 | Apply that rule to MMLongBench-Doc. |

All ties favor the earlier slot. For a document with more than two pages, an output triple records the earlier selected page, the later one and the position of the winner inside that pair. All indices start at zero. A separate plurality choice counts wins over the known batch of questions on each display.

The command compares the resulting choices to the source routines in [choices.py](analysis/choices.py) and [fetch_design.py](rerun/fetch/fetch_design.py), then to [the recorded digests](data/decision-digests.json). The tests strip all fields except scores on all 519 long-document displays and check that the input and the output remain identical. Changing a strict two-page preference changes just its corresponding choice. The isolated mode makes the inputs easy to inspect. It is not a filesystem security boundary.

The command `python -BS verify_selection.py --readings` also compares the recorded slots in the width experiments, the paired receipt studies (including the 3B weighting-onset run), the two [document timing experiments](PAGE_ONSET.md), both [document quota runs](NEUTRAL_PAGE.md), both [all-sites document runs](HARD_ALLOCATION.md) and the longer-document interventions with choices obtained from those same numeric inputs. It checks decisions, without using answer quality to select a page. The same preview can be reused. For example, each document quota run makes 834 comparisons against the same choices, preserving 126 errors. Across all listed experiments the command checks 19,257 recorded slots or page pairs. This comprises two copies of each of the 1,088 photo and 288 test receipt decisions, five of the 1,488 additional receipt decisions, eight of the 834 two-page decisions, and one of the 2,393 longer-document decisions. The 6,091 requests count each preview decision once, irrespective of how often it is used. Use `python -m analysis.choices` for other reader-specific experiments and [the width guide](RATES.md) for the preview protocol.

The [eight-reading study](FACTOR.md) uses a new 7B preview on separate pairs. Its 1,808 decisions sit outside the counts above. `python -BS factor_choices.py` projects the recorded data to 904 score pairs before sending just those numbers to a child process. The presence question uses the larger score. The absence question uses the smaller one. Either tie goes to the first image. These decisions hold across both layouts and all eight readings.

On the [additional one-cue pairs](HINT.md), `python -BS hint_choices.py` repeats the isolation check for 348 new score pairs and 696 decisions. The same decision fixes the allocation in all four wordings. In the opposite-word control only the named side changes. These choices are also separate from the earlier counts.

The [eleven-weight menu](SUFFIX_MENU.md) reuses 2,110 preview score pairs from these panels. Run `python -BS prefix_menu.py --json` to rebuild the 4,220 choices from the new run in a separate process. The counts overlap previous panels. The choice of image is separate from selecting a suffix weight with calibration grades.

These checks begin with **fixed eligible inputs and stored scores**. Annotations helped construct paired questions and define evaluation sets. In particular, the external panel is filtered using single-page metadata. Labels also define grades and choices made in hindsight. Reconstructing the selected slots verifies a mapping from scan scores to decisions. It cannot independently verify how the images or prompts were chosen, infer whether a model encountered a document in training, or exclude signals in the stored scores. For those inputs and the ranking protocol see [the document design](DOCUMENTS.md) and [the two-page reader](FETCH.md).
