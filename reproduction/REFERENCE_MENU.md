# When is the missing-answer threshold exact?

This additional check followed the [common reference study](REFERENCES.md) and a reviewer observation. All 60 comparisons keep the original default ANLS scores. An affected key can now gain any number of nonblank outputs recorded for the same request across readers, display orders and answers. The additions are artificial. A score flip does not show any candidate is a plausible answer. All sampling decisions stay fixed.

Orient the contrast so its starting sign is nonnegative. Within one key, consider any set of extra answers. For each output with negative weight whose grade increased, retain one addition giving it its highest credit. Removing the other additions leaves these gains intact. The grades with positive weight can only decrease or stay fixed. Thus some optimal set has at most one addition per improvable negative class. An output with no contribution to any of these gains can be ignored as a candidate. Two candidates with identical vectors of improvements are interchangeable.

The [search](analysis/reference_menu.py) processes observed strings one at a time. It records the coordinatewise maximum of the current gains and a new candidate's gains. For each vector it retains a shortest witness. A separate search selects one maximizing explanation per target class, with a skip option. Integer arithmetic, the maximum rule for multiple references and the dyadic scaling in the original study apply to both. The largest losses across requests determine the first sign change. If this threshold equals the earlier relaxation, unrestricted additions also require exactly this many keys. Otherwise only the finite menu is solved.

```sh
python -m analysis.reference_menu --out complete-additions.json --check
```

Each certificate gives zero-based request ordinals and response classes in the anonymous input. They share one updated key across both displays and every reader. Each column uses its own adversary. A null threshold indicates no crossing. The fields `prior` and `at` give signed gaps just before and at the first crossing or at exhaustion of the menu. The original tie has threshold zero.

To regenerate the check with the private model outputs, follow the original reference instructions. Then run `python -m rerun.reference_menu --work work`. This [replay](rerun/reference_menu.py) restores the strings locally, extends each selected key once with the indicated whole set, and checks the regraded signed sum. No text is exported.
