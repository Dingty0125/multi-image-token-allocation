# How many switches are recoverable without the original links?

Run the checks from this directory using Python 3.11 or newer and the [analysis dependencies](requirements-analysis.txt).

```sh
python -m analysis.width_links
python -m unittest discover -s tests -p test_width_links.py
```

A forward switch requires B=0 and O=1 at both widths, with C alone correct at the smaller width and M alone correct at the larger. Reverse exchanges C and M. The net equals forward minus reverse. It counts switches on matched requests. The [change in signed recovery](PORTABLE.md) is a different quantity. Each forward switch contributes two units to that change, with additional contributions from other transitions and changes in membership.

We use both grades on the original photo and two receipt panels. All requests are binary there. The four-bit table at a given width counts the joint outcomes of B,M,C,O. Consider someone who has summaries from two widths and wants to know how many switches occurred.

| Available information | Allowed variation |
|---|---|
| Pooled | Preserve the full four-bit table at each width. Reassign whole records across requests. |
| Group | Preserve both full tables separately within every display pair of eight requests. Reassign records only within that pair. |
| Endpoints | Also hold each request’s two B,O grade pairs fixed. Within each width and each B,O row of a group, rearrange the joint M,C labels. |
| Common | Also preserve the separate M,C histograms among requests with gains at both widths in each group. Rearrange their matches across widths. |

In the last row the links between the two M,C decisions on the common gains are still missing. None of these summaries fixes which text a particular intervention generated. Completions are logical binary tables and may not be realizable by any model.

## Sharp ranges

Consider one independent block. Let the sets of available positions at the two widths have sizes a,b, intersection k and union n=a+b−k. For the pooled and group releases set a=b=k to the entire panel size or group size. For the endpoint release the available sets are the two gain sets. For the common release both sets equal their intersection. At the smaller width let x and u be the numbers of forward and reverse labels. At the larger width let y and v be the corresponding numbers. For example, x counts C-only gains and y counts M-only gains on their respective available sets.

The forward count ranges from max(0,x+y−n) to min(x,y,k). There are n possible slots and only k can count twice. To minimize overlap, first place labels outside the shared slots, then fill opposite ends of the intersection. To maximize overlap, align the largest possible common subset first. All other labels can fill the remaining slots at their own width. Reverse has the analogous range with u and v.

For the net, bounds on each direction alone can be loose. For example, with one forward and one reverse label on each side of two common slots, either both match or neither matches. The net is always zero. Its sharp general bounds are

```text
max(−min(u,v,k), x+y−n) ≤ forward − reverse ≤ min(min(x,y,k), n−u−v) .
```

If r reverse labels match, these r places are unavailable to either forward label. At least max(0,x+y−n+r) forward matches are forced. Subtract r and use r ≤ min(u,v,k) to get the lower bound. Attain it by first matching r=min(u,v,k) reverse labels and then minimizing forward overlap on the remaining slots as above. The two labels at a width are disjoint, so each side has enough space. Filling the remaining reverse labels cannot increase their overlap, as either one side has none left or all k shared slots have already been used. Exchange the roles and negate to get the upper bound. Rearranging the remaining labels with their full within-width records preserves the released histograms. Independently sum the extrema over blocks.

Every integer between these net endpoints is attainable. The allowed within-side permutations are connected by transpositions. A transposition can change the net by at most one. If it exchanges the two active labels and both matches change at once, one matched pair contributes +1 and the other −1, so their joint creation or loss makes no change. An exchange involving an inactive label affects at most one match in the net. For reassignment across slots present on only one side, treat the absent side as inactive. This proves the interval property without assuming that all combinations of the two directional extrema are attainable.

## Example

On the additional receipts, 3B, fixed total, parsed amounts, the observed counts are 55 forward and zero reverse. The sharp **net** ranges are −13 to 166 pooled, 7 to 100 grouped, 21 to 83 with B,O aligned, and 53 to 61 on retaining the two histograms for shared gains. Correct answers at a single width do not fix this transition count. To recover it directly, keep a four-by-four transition table on common gains within each group, or keep the request links themselves.
