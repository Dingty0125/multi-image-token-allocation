# What an ordinary split sweep can miss

A split sweep reports how an answer changes as the number of retained sites shifts from one source to the other. This audit asks whether those answers reveal which of two additional interventions scores higher. See [the rate grid](RATES.md) for B, M, C and O. The measurements here use native coefficient total K. The photo and receipt tests retain K = 288 of 768 sites. The page test retains K = 384 of 1,536.

## Recompute from the graded data

From the reproduction root, use a normal Python interpreter with assertions enabled.

```sh
python -m analysis.edges e3heval3 e3ceval3 e3deval3
python -m unittest discover -s tests -p 'test_edges.py'
```

Names beginning with `e2` contain the screen. Each `e3` table also includes the corresponding screen, so use just one per dataset for the final analysis. The `sm` development checks force the replay branch. A separate illustrative search over other rankings uses different selection rules.

## Nine priorities for each request

Let T denote the preview-selected source, including incorrect choices. Let R denote the other. Each reader has one ordered list per source. Break score ties by index. An adjacent exchange at count r swaps ranks r and r+1 using one-based positions. Choosing the top s items and restoring spatial order gives the original sequence for every s except r.

Index the policies by a pair (i,j), each drawn from 0, T, R. The first digit selects one exchange at the balanced count K/2 on T or R, or no exchange. The second digit does the same at count 7K/8 on T or K/8 on R. The policy 00 keeps both original rankings. At fixed K, the second exchange affects only the physical split with 7K/8 positions in T. The first affects only the balanced split. All other splits have identical ordered inputs across the nine policies, including positions. This argument uses deterministic execution and the same evaluation layout per physical split. It does not imply identical outputs across different numerical backends.

At these two splits each assigned direction has three B and three M responses indexed by i, and three O and three C responses indexed by j. The three B responses are shared across the two assignments. One screen thus needs 21 distinct calls per request. A new process rechecks each orientation with any matching B token traces and differing M traces or matching O traces and differing C traces. The trigger uses no reference answer. The analysis retains the full denominator and uses the actual preview orientation.

## Reading a row

Under `data/edges`, each request has a group, display, assigned and annotated slots, four boundary score gaps and tables. The three values of an action are in 0,T,R order. Each value stores the local equivalence class of generated token IDs through the first stop, primary and literal scores, truncation flag, and smallest gap between the two largest logits. Compare classes only within one request. Gaps in `gaps` refer to the ranking, separately from the token logits. A zero boundary gap still has a deterministic ranking. A zero generation gap fails the stability check.

* `batch` holds the original split execution.
* `again` and `reverse` hold the re-created split execution in the two batch orders.
* `single` stores individual reads. `plain` stores ordinary unsplit control reads of B and O.
* `positive` removes screen outcomes with ties or truncation. `stable` requires each of a policy's four answers to agree in token class and scores across the relevant runs, with no tied generation step or truncation. Unverified policies contribute zero to a lower bound and leave the denominator unchanged.

Within one request, group policies by their pair of ordinary B,O token classes. Each such class has the same complete ordinary answer curve under the fixed-width argument above. For a policy, label its crossed comparison by the sign of M minus C. The analysis uses a tolerance of 1e-12. The flag `base` finds a different sign within the class of 00. The flag `any` allows any pair, `opposite` requires strict signs in both directions, and `gain` requires different signs with O scoring higher than B. The flag `four` counts requests where one class realizes all four binary M,C outcomes.

## Conditional error

Imagine giving the observer the reference, all candidate response tables, the complete ordinary curve, and the physical counts. The hidden policy is uniform on the nine candidates for this single request. The observer cannot read masks, inspect the priority, query logits or run a new model. For a class of size n, guessing the most frequent sign makes n minus its frequency errors. Add these counts over the classes. This gives `misses`. For one additional reading, partition each class by i or by j. Sum the residual errors within the parts and take the lower of the two totals separately for each ordinary class. This gives `errors_one`. A single fixed-width split can see at most one edit, even if the observer chooses a weight change. On the complete table every ordinary class is a Cartesian product. M or C then reveals the score needed to use the better partition. Removing unverified policies gives conservative error counts because every decision rule incurs at least as many errors on the larger set.

Divide counts by nine for `missed` and `after_one`. The `estimate` fields weight requests equally within each group and groups equally. The resulting rates refer to a specified finite candidate distribution. No assumption is made about a real system's distribution of policies. Sharing a single hidden policy over many observations, varying total width, or revealing masks can change what an observer can infer.

## Interpreting replay failures

Run `python -m analysis.edge_flags e3heval3 e3ceval3 e3deval3` on the [photo](data/edges/e3heval3.json.gz), [receipt](data/edges/e3ceval3.json.gz) and [two-page](data/edges/e3deval3.json.gz) rows. In the photo export the earlier example with zero-based run offset 118 is group 64, marked by `selected_example` on each of its eight requests.

For each request with a `base` difference at screening and none after confirmation, take all pairs of 00 and a policy that shared its B and O traces but disagreed in sign. For each such pair the audit checks the four answers of each policy over every corresponding execution, with the plain check confined to B and O. The `request` count flags any occurrence anywhere on the request. The `some` count requires occurrence within at least one of these policy pairs. The `every` count requires it within each one. Each is a count of requests. The number of policy pairs is reported separately under `comparisons`. An issue on an unrelated answer can contribute to `request` alone. Flags can overlap. A tie is a zero minimum token gap through stopping, and a change in token trace may preserve the grade.

Confirmation is per request and policy. Each of the four relevant outputs must pass. The `verified` statistic is the fraction of the nine policies passing this test. Multiply its `total` by nine to recover the number of eligible combinations. A separate, stricter sensitivity check requires all three B, M, C and O entries in the assigned direction to pass. Its counts are under `all.primary.stability.all_arms_clean`, `all_arms_base`, `all_arms_misses` and `all_arms_one`. In both checks an untested combination contributes zero to the bound. Keeping the denominator fixed avoids treating the replayed subset as a random sample.
