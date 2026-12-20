# Which extra grades can change a signed recovery comparison?

This is an offline evaluation tool. It takes two aligned files of grades on the same requests. A new policy must be specified without the test answers. The tool uses grades only after selecting and scoring the six readings. Its purpose is deciding what else to score for a specified statistic.

## Two distinct questions

Use the [paired convention](PREFIX_PAIRING.md). List the predicted image first, retain at least one key on both images, and use the native total. A bit of 0 gives equal totals and 1 gives the fixed 7 to 1 split. The bits specify the retained **counts**, the **prefix** multipliers summed as if all sites were visible, and the **suffix** sums from the question through decoding. On every active row, a key's multiplier is its image's nominal total divided by its image's retained count. A name such as QP takes M from Q and C from P.

| Reading | Bits | Meaning |
| --- | --- | --- |
| B | 000 | Ordinary balanced reference |
| O | 111 | Ordinary reallocation |
| M at P | 011 | Balance counts, skew both sums |
| C at P | 100 | Skew counts, balance both sums |
| M at Q | 001 | Skew only the suffix |
| C at Q | 110 | Balance only the suffix |
| Missing T | 101 | Balance only the prefix |
| Missing Z | 010 | Skew only the prefix |

On the observed B to O corrections, QP matches balanced nominal prefix sums between the controls, and PQ matches skewed sums. Fully fixing the prefix assignment changes the anchors too. QP then uses B to T, and PQ uses Z to O. The two new anchors need different prefixes from ordinary O and B, respectively. They would share their prefix calculations with C at P and M at P under matching numerical conditions. For the historical and paired samples in `analysis.anchor_profiles` neither outcome was measured. The number of grades needed cannot tell us the corresponding scores or winners. The [eight-reading study](FACTOR.md) measures both on a separate text-matched photo sample and checks the signed sums against dense scores.

A different, fully measured question in the study asks whether an ordinary correction also survives a test against O pointing the opposite way. Let V be that reversed grade. At each threshold require B and V to fail and O to pass. This restriction leaves the interval (max(B,V), O]. V is a separate allocation. It does not supply T or Z.

## Which grade requests are indispensable?

For a control pair scored m,c, only thresholds in (min(m,c), max(m,c)] can contribute to M minus C. Take the intersection with each interval below. Its length must be positive to require a grade. A shared boundary alone contributes zero.

| Mode | Signed totals returned | Possible gain thresholds | Query |
| --- | --- | --- | --- |
| `fixed-101` | QP | (B, 1] | T |
| `fixed-010` | PQ | (0, O] | Z |
| `fixed` | QP and PQ | Each as above | Separate T and Z queries |
| `reverse-same` | PP and QQ | (B, O] | V for their union |
| `reverse-crossed` | QP and PQ | (B, O] | V for their union |
| `reverse` | All four | (B, O] | V for their union |

This is exact for independent, unknown per-record grades. When a grade is requested, changing it alone from 0 to 1 changes at least one signed sum. No other unknown grade has to change. An algorithm correct for both inputs cannot leave it unread. Conversely, every unrequested grade has zero possible contribution. This argument concerns the specified vector of signed sums. Asking for gain mass, individual recoveries, a ratio, a joint table or a complete set of model outputs has a different cost. An adaptive decision about a sign alone can also have a different cost.

Each record has weight 100 divided by the number of groups and by the original size of its group. All records stay in this denominator. Known relationships between missing grades can change the minimum. A model call reused across different reference answers can furnish multiple grades. The theorem counts grade requests. It makes no time or memory guarantee.

## Try the interface without a model

Run these commands from `reproduction/` with Python 3.11 or 3.12. Use a fresh example directory.

```sh
mkdir anchor-example
python -BS onset_example.py --photos familiar --export P > anchor-example/P.csv
python -BS onset_example.py --photos familiar --export Q > anchor-example/Q.csv
python -BS anchor_screen.py --mode fixed anchor-example/P.csv anchor-example/Q.csv > anchor-example/fixed.json
python -BS anchor_screen.py --mode reverse anchor-example/P.csv anchor-example/Q.csv > anchor-example/reverse.json
```

The first manifest requests 107 grades for 101 and 199 for 010 on 283 distinct records. The second requests 115 opposite grades. These sets need different data. Each manifest records the mode, width, number of records and a digest of the aligned input grades, groups and identifiers. For a real evaluation keep both CSVs private. Check the selection, reader and query definitions separately. The digest does not establish their meaning.

For an end-to-end example, generate a separate synthetic panel with one record. M succeeds, C fails, and the reversed allocation gets one quarter credit.

```sh
printf 'group,request,width,B,M,C,O\ng,r,8,0,1,0,1\n' > anchor-example/P-toy.csv
cp anchor-example/P-toy.csv anchor-example/Q-toy.csv
python -BS anchor_screen.py --mode reverse anchor-example/P-toy.csv anchor-example/Q-toy.csv > anchor-example/toy.json
python -BS -c 'import json,sys; x=json.load(sys.stdin); x["queries"][0]["grade"]="0.25"; json.dump(x,sys.stdout)' < anchor-example/toy.json > anchor-example/filled.json
python -BS anchor_screen.py --mode reverse anchor-example/P-toy.csv anchor-example/Q-toy.csv --filled anchor-example/filled.json --exact
```

All four signed totals equal 75 points. For other inputs provide one decimal grade in [0,1] per requested record and reading. Keep string identifiers and the rest of the manifest fixed. A decimal string preserves precision across tools. The order of queries can change. The evaluator rejects missing, repeated and extraneous entries. `--exact` emits point results as fractions in strings.

## Rebuild the complete tables

```sh
python -B -m analysis.anchor_profiles
python -B -m unittest discover -s tests -p test_anchor_screen.py
```

Use the analysis dependencies documented in the [main guide](README.md). The archived loaders can read the full files for consistency checks. The selection function sees only the six linked grades. In the replay, a guarded lookup passes one reversed grade per selected record to the estimator. A separate dense pass through threshold intervals verifies the totals. The same-arm diagonal copies agree in the paired 18-row runs. Full exchanged layouts are available on the paired photos. The document records retain a single evaluation layout. Historical and 22-row runs are shown separately. Record numbers are local to each file.

The `fixed` field of each panel gives individual sharp endpoints for the possible signed contrasts, separate counts needed for both unsigned totals or the gain, and a sufficient retention condition. The `witnesses` on the paired 18-row photos are hypothetical completions. When a record is ineligible under any value of one missing anchor, the construction keeps that anchor at its ordinary grade. The `one_way` field contains observed checks, with SHA-256 of the byte mask in file order (one byte of 0 or 1 per record). Every comparison uses the full original grouping. Choices, references and initial grading costs are already incurred. These measured-grade results do not cover arbitrary regrading of ties or capped generations.
