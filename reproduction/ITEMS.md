# Sensitivity to repeated menu items

Use Python 3.11 from this directory with the analysis dependencies installed.

```sh
python -m unittest discover -s tests -p 'test_item_components.py'
python -m analysis.item_components
```

The second command needs all three [receipt executions](HISTORIES.md). It checks the identity of the overlap file, rebuilds the selected slot from the numeric preview, reconciles the group, display, prompt and slot in every execution, and checks both grades of every earlier endpoint against its original record. Grade `score` is parsed correctness. Grade `literal` uses the exact answer criterion, stored in the earlier exports as `exact`.

## Rows

There is one row per reader, grade and execution. Each pair contributes eight requests at both widths under the same recorded preview. Each execution defines its own gain indicator at each width, equal to one when the base fails and the joint action succeeds. See [the receipt controls](RECEIPTS.md) for the four actions.

* At width 384, A sums M minus C over all included requests and D sums it over the gains. Both are signed counts. Dividing either by eight times the number of pairs gives the contribution per request. Dividing D by the number of gains gives a different conditional quantity when this number is positive.
* The `gains` count is at width 384. The `common` count is the number of requests gaining at both 96 and 384. A forward switch on this common set changes from C alone succeeding at 96 to M alone succeeding at 384. A reverse switch changes from M alone to C alone. The eight binary grades have no unspecified entries in either event.

## Choosing and removing groups

The [overlap metadata](data/overlap.json.gz) derive from a fixed lexical graph on 186 pairs. The construction in [rerun/overlap.py](rerun/overlap.py) case-folds item names, keeps only the letters a through z and drops names shorter than six letters. An exact remaining name shared between two pairs creates an edge. The graph has 91 connected components. Use all 186 pairs, the 108 outside the largest component and the 67 singleton pairs with no such item in the earlier development or test selection. Keep the original graph fixed.

The `erase` object gives the minimum number of whole components whose removal from the full set yields zero or a change of sign in A, D and the forward count minus the reverse count, separately. Retain at least one component. Zero indicates an original tie. Null indicates that no permitted deletion suffices. For a nonzero total, multiply each component contribution by the sign of the total and sort from largest to smallest. Any set of a given size can remove at most the sum of the corresponding initial segment. This bound is attained, so the first qualifying size is minimal. A tie can result from erasing every gain or every switch.

This is a retrospective check of concentration. Removing a component can remove 78 pairs at once. Sharing a word does not establish correlated errors or a common merchant. A distinct menu does not guarantee independent observations. These counts neither amend the primary uncertainty estimates nor establish replication on a separate population.
