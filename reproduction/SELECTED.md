# How many unchosen answers need a grade?

The [slot-count check](MARGINS.md) holds the full answer table fixed. This diagnostic asks what happens when part of that table is **missing**. It can be used with no model-specific software.

## Try a small log

From this directory run the following commands in Python 3.11 or 3.12. The log reader needs only the standard library.

```sh
python -m analysis.selected_log example/selected.json --goal switch --next 1
python -m analysis.selected_log example/selected.json --goal switch --next 1 --extra example/extra.json
```

The [example](example/selected.json) gives the selected slot and grade on seven synthetic input rows. The first request is for slot 0 on row 2. The [two extra grades](example/extra.json) give that answer and the next one. Together they force a strictly positive own gain and a nonpositive majority margin J. The upper limit for J is −1/128. The borrowed score relative to uniform could still have either sign. The two target signs have been decided, so the second command requests no more grades. The complete counterfactual table would need seven.

Each object in the input list describes one **fixed ordered display**. `pages` is the number of possible favored slots. `chosen` lists a zero-based slot for each distinct question. `grades` gives one number in [0,1] per question under that decision, after averaging duplicate references. An integer, decimal or a quoted fraction such as `"2/3"` is valid. `group` is an integer or string specifying the resampling unit. Groups have equal total mass before conditioning on availability of a second question. Split each group’s weight equally across its distinct input rows. Retain singleton displays in this denominator, then omit them and renormalize the remaining weights. Optional `denominator` gives the original group size if some displays are omitted. It must agree within a group and cover all included rows.

A candidate additional grade is indexed by its row among the remaining inputs, in file order, then by its slot. Both start at zero. The optional extra file contains a list of unique triples `[row, slot, grade]`. Append a newly graded response to this file and repeat with `--next 1`. With a larger batch, the ordering stays fixed until the next call and can pass the earliest possible stopping point.

## Meanings of the bounds

C uses each question's own slot. O gives a question the slot selected by a uniformly sampled different question in the same display. Z averages one reader action per slot uniformly. In particular, Z is not a single balanced read. In a display with n requests and m slots, let aᵢ be the selected slot and hₜ the number selecting t. Set rᵢₜ = (hₜ − 1[aᵢ=t])/(n−1). If gᵢₜ denotes a grade, the coefficients multiplying it are the following, each times the row weight.

| Diagnostic | Coefficient |
|---|---|
| O | rᵢₜ |
| C − Z | 1[aᵢ=t] − 1/m |
| O − Z | rᵢₜ − 1/m |
| J = 2O − C − Z | 2rᵢₜ − 1[aᵢ=t] − 1/m |

Each action always answers the recipient question. Conditional on the slot, all suppliers must give that recipient the same reader input and score. Holding the recipient's own within-page ranking fixed satisfies this condition. Borrowing the entire question-specific ranking instead can invalidate it.

Each missing grade varies independently from zero to one. For the lower bound add the smaller of zero and its weighted coefficient. For the upper bound use the larger. Add observed contributions exactly. Since each unknown is free to attain the relevant endpoint, these marginal ranges are sharp for the stated box, even though different diagnostics can require different completions. A model, repeated physical input or a discrete grader might rule some completions out. No independence of observed samples is assumed.

A strictly positive C−Z and a strictly positive J imply that the borrowed decision retains more than half of a positive gain. `positive_signs` reports each sign as true if its lower endpoint exceeds zero, false if its upper endpoint is at most zero, and null otherwise. `complete` asks for **both** signs to be known. A false value of `majority` alone can mean the evidence is inconclusive. `positive` asks only whether O−Z is guaranteed positive. If a display is unanimous, every recipient inherits its own slot. O equals C there, and J equals C−Z. No more grades are needed to identify O on that display. If Z is unknown, even unanimity does not by itself certify a strict advantage over uniform.

## Less detailed logs and known totals

Omit `grades` on every repeated display and supply an exact overall `--own` value to retain C alone. For this calculation the order of the chosen slots on each display is arbitrary. The multiset of weights and coefficients for selected and unselected entries depends only on slot counts. Supply a known `--uniform` average to add Z when all repeated displays have the same number of pages. The uniform reference must match the weights and the actions exactly. A rounded or sampled score does not have this interpretation.

For a known C and common m, the selected entries have total weighted credit C and the remaining entries have total mZ−C when Z is supplied. Within each free set with total credit b, let wᵢ be entry capacity and qᵢ the coefficient before weighting. Place the credit on increasing qᵢ for the lower endpoint, allowing a fractional last entry. Each unit of credit moved from a larger to a smaller coefficient weakly decreases the sum. At the last used price p the value equals

    p b + ∑ᵢ wᵢ min(0, qᵢ − p).

This lower bound holds at every price by writing each weighted score as p times the assigned credit plus the remainder. Negate the objective for the upper endpoint. If b is zero any price at or below all coefficients suffices. If all selected grades are known, substitute them directly. The additional-read commands instead require all selected grades and no supplied Z.

## Priority and stopping

For missing entries, a measured grade removes exactly the absolute weighted coefficient from that diagnostic's interval width. The k largest remove the most width after any fixed k unit-cost reads. This does not necessarily minimize the cost of determining a sign. A diagnostic can have a narrow interval that still crosses zero. A known completion can tighten a **lower** bound by varying amounts depending on its grades. Sorting those tightenings instead is a hindsight lower limit on the number of reads required to certify one positive sign. It cannot direct new model calls.

Use `--goal J` or `--goal C-Z` for fixed priorities, with row and slot breaking ties. `--goal switch` targets J until its strict positivity is decided, then C−Z if necessary. Other accepted single targets are O and O−Z. For a fixed priority, inspect `complete` before requesting more calls.

## Reproduce the measured comparisons

With NumPy installed, run the following. Output includes exact endpoints or deterministic costs and the common-permutation summaries. Each panel is evaluated on its original weights. The last command needs the completed location, session and independent page studies.

```sh
python -m analysis.selected_cost double
python -m analysis.selected_cost triple
python -m analysis.check_order double
python -m analysis.check_order triple
python -m analysis.stop_sign double
python -m analysis.stop_sign triple
python -m analysis.stop_sign extensions
python -m unittest discover -s tests -p 'test_select*.py'
python -m unittest discover -s tests -p test_stop_sign.py
```

The first two panels are retrospective. Each priority is also compared on 1,000 common PCG64 permutations. An order is used directly for uniform, and to break exact ties in each priority. Entries lo, q50 and hi are the 50th, 500th and 950th ordered counts. A difference is the first method minus the second. The additional intervention tables reuse the same documents and questions. The extension tests use only the recipient’s own RI sites, only the original joint cached menu actions and both isolated page actions, respectively. The page choices come from the long preview for the first two interventions and from the two scored image prefixes for the last one. Uniform donor exchange here is distinct from pairing by source.

The unit of cost is one additional distinct row-slot grade. Count reversed displays separately. This procedure replays a hidden part of a completed experiment. It measures no runtime, training cost, human grading effort or change in sampling uncertainty. A sign forced on one finite table is a different statement from a simultaneous confidence bound for a new population.
