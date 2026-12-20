# One physical page for all the questions

Use the complete [answer table](CENSUS.md) and the frozen [page selector](DOCUMENTS.md). This secondary analysis uses the same readers and outcomes. It extends [the two-page comparison](QUESTION_MATCHING.md) to every physical page of each retained display. The design was fixed after seeing page localization, while the answer run was in progress, before examining its grades.

## What the upper bound covers

Fix an ordered display with n distinct question inputs and m physical pages. The matrix x contains the score when a question reads a particular page at 384 visual positions, using the same answer implementation, prompt and ranking. Average all reference records attached to identical model inputs before choosing any maxima. All analyzed questions within one display have equal weight.

* C uses each question's own predicted page h. It pays for 192 visual positions per physical page for selection, in addition to the 384 for answering. The prediction uses no answer or annotated page.
* U is the best column mean of x. The page can be chosen separately for each display with all of its answer scores in hand. Even a randomized rule with the same distribution over pages for every recipient on the display has expected score at most U, by convexity.
* V is the mean of the row maxima. It allows each question its own best page in hindsight. V minus U is the largest achievable improvement on U within this menu. V minus C is the part that the measured selector misses. Their difference is C minus U.
* F, Z and Share use the first page, a uniform physical page and a uniform first supplier's choice. These references are computed from the same measured cells.

These bounds are confined to the observed one-page answer menu. A rule that changes the crop, page order, budget, reader or mask is outside it. A negative C minus U is compatible with every practical shared-page method losing to C. A positive C minus U leaves the selector's added cost to evaluate. Neither hindsight policy can be deployed from the answer scores on a new question. The comparison concerns this set of recipients and can depend on how many there are in a display.

## Reproduction

After verifying the complete census, from this directory run

~~~sh
python -m analysis.common_page
python -m unittest discover -s tests -p test_common_page.py
~~~

The program requires NumPy. With new physical and answer tables use the same --data option as analysis.census. Values are fractions and use the original census weights. Scores are computed for all four metrics. Displays with positive, zero and negative C minus U use a tolerance of 1e-10 and are counted without weighting. For a recipient exclusion the maxima are recomputed, empty displays are removed and the original question weights are renormalized. Share still draws among all prior suppliers. The size summaries use two, three to four, or at least five recipients in unfiltered displays.

The nominal 95% family uses MP U minus C, external C minus U, MP V minus U and external V minus U. The first two signed lower limits must both be strictly positive for the specified separation. The last two participate in calibration only. The output distinguishes separated from all_positive. Replicate intact components with their weights, 10,000 draws at seed 261318 in MP then external order. Retain the 55 inactive MP components for the main clustering. Compute the maximum absolute centered standardized deviation on each draw, then take its 9,500th order statistic. Repeat from the same seed under broader clustering. Any degenerate coordinate invalidates the family. The limits describe variation in the current display scores under these group definitions. They omit design selection and do not estimate a supremum over unseen questions.

For tied or capped outputs, allow each free physical answer one ANLS grade in the unit interval across all uses of that call. C minus U is the minimum of the gaps between C and each fixed column. All gaps are nondecreasing in the selector's chosen calls and nonincreasing elsewhere. Give free chosen answers zero and other free answers one for the lower endpoint, reversing this for the upper endpoint. Recompute the best column each time. A call appearing on both sides of one gap cancels. These are sharp bounds under independent physical calls. Coupling identical inputs further can narrow them. The first flag set includes first-step ties and true caps. The second uses ties at any step and true caps. An end token on the last allowed step does not count as a cap.
