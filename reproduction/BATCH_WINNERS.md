# One enriched winner per known batch

This optional descriptive check uses the completed [two-page experiment](FETCH.md). It requires no extra model calls. Every question keeps its own retrieval scan, pair, order, winning page and 384 reader sites. One knows the complete batch of distinct questions within each ordered display before answering. Count the most frequent winner in each display, breaking ties by earliest original slot. Use O when this slot wins and X14 otherwise. The choice ignores weight, evidence annotations and answers. The rule maximizes the number of inputs that can use O under this restriction. A streaming system that sees questions one at a time lacks the same information.

All methods have a common store of the first 192 ranked features per page, the corresponding indices and the next 144 destination indices. Charge 576 KiB of extra BF16 feature payload once per enriched slot. Sharing applies within each ordered display only. Keep identical images at different physical slots separate. Acquiring the next 144 vectors allows O and V8 on a question only when the enriched slot wins. Hard would need more vectors. This calculation concerns a logical payload given an available backing store. It does not reduce scan work or measure latency.

| Collection | Displays | Distinct winners within displays | Multiple winners | Tied plurality | Inputs using O with one slot |
|---|---:|---:|---:|---:|---:|
| MP | 398 | 872 | 267 | 85 | 1,256 / 1,918 |
| External | 121 | 414 | 120 | 81 | 173 / 475 |

These are counts on the original scan, including ties and erroneous choices. The cost for X14 throughout is zero extra vectors. The one-slot and all-winner costs in KiB are 229,248 and 502,272 on MP, and 69,696 and 238,464 externally.

Let g = max(o−b,0) be the gross improvement in study ANLS of O over B on a physical input. An action with grade a covers max(0,min(o,a)−b) of it. Let Z be the largest grade among the eighteen reuse settings, and let l = max(o−Z,0). A slot's H is the sum of the original normalized weights times l over questions on which this slot wins. Let G and L be the panel means of g and l. Each gain-dependent quantity uses reference answers.

* With one enriched winner per display the minimum total uncovered gain `R_star` is L minus the sum of the largest H in each display. Every unenriched request loses at least l because Z includes B. Enriching the designated winner allows its requests to cover the entire gain by using O. One attains this minimum by looking at answers both to choose a slot and to pick a reuse setting where needed.
* At the fixed plurality page, `R_P` subtracts the selected H in each display instead. Reuse choices can still depend on answers. With X14 as the fallback the actual loss `R_X` sums the weighted max(0,o−max(b,x)) over misses. Here x is X14's grade. Thus 0 ≤ R_star ≤ R_P ≤ R_X ≤ G.
* A count of positive H gives the minimum distinct enriched slots needed to cover every improvement with the cap removed. A one-slot cap can achieve this exactly if each display has at most one positive H. This statement only concerns this menu and the original assignments.
* Ordinary study ANLS can favor a rule that misses some gains. The difference from X14 is the weighted sum of o−x on questions where the selected slot wins. The deficit relative to O is the same sum on the remaining questions and can be negative. All three means use the complete panel.

After creating and checking the full report as in [the reader instructions](FETCH.md), run these commands from this directory. The unit tests use invented outcomes. The second command requires both completed anonymous data files. For regenerated files, use `work/regenerated.json` and append `--data work/graded/transfer`.

~~~sh
python -m unittest discover -s tests -p 'test_batch_winners.py'
python -m analysis.batch_winners work/reader-report.json
~~~

Scores and losses are in credit units. Multiply by 100 to obtain points. The report is descriptive and separate from the 12 simultaneous comparisons.
