"""Paper sections K and L. Check paired estimates with the standard library.

Use Python 3.11 or 3.12 with assertions on. These are point estimates only.
Use the interval and sensitivity calculations in HISTORIES.md and FETCH.md
for the strength of evidence on each contrast.
"""
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'


def read(path):
    with gzip.open(DATA / path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def receipt_units(a):
    """a[width][treatment] is a binary grade. Zero out ineligible terms."""
    low, high = a[96], a[384]
    gains = [int(b['U0'] == 0 and b['V1'] == 1) for b in (low, high)]
    common = gains[0] * gains[1]

    def differences(b):
        joint = (b['U1'] - b['V0']) - (b['copyU1'] - b['copyV0'])
        fresh = b['F1'] - b['F0']
        prefix = F(b['UU0'] - b['VV0'] + b['UU1'] - b['VV1'], 2)
        return joint, fresh, prefix

    effects = [gains[0] * (low['V0'] - low['copyV0']),
               gains[0] * (low['copyU1'] - low['U1'])]
    for u, v in zip(differences(low), differences(high), strict=True):
        effects.append(common * (v - u))
    return [*gains, common, *effects]


def receipts(panel, grade):
    """Choose the predicted orientation, never the annotated one."""
    index = panel['fields'].index(grade)
    columns = {key: j for j, key in enumerate(panel['columns'])}
    assert len(columns) == len(panel['columns']) == 162
    assert panel['groups'] == 186 and len(panel['examples']) == 1488
    tags = 'U0 U1 V0 V1 copyU1 copyV0 F0 F1 UU0 UU1 VV0 VV1'.split()
    totals = [0] * 8
    for i, row in enumerate(panel['examples']):
        assert (row['group'], row['display'], row['prompt']) == (i // 8, i // 4 % 2, i % 4)
        selected = row['slot']
        assert selected in (0, 1)
        values = row['values'][index]
        assert len(values) == 162 and set(values) <= {0, 1}
        by_width = {}
        for k in (96, 384):
            # The balanced reading is shared across both orientations.
            by_width[k] = {t: values[columns[f"{k}.{0 if t == 'U0' else selected}.{t}"]]
                           for t in tags}
        totals = [x + y for x, y in zip(totals, receipt_units(by_width), strict=True)]
    return totals[:3], [F(v, 1488) for v in totals[3:]]

def sources(panel, grade, k=384, w=0):
    """Recheck source assignment and the four-way comparison without a tensor library."""
    from collections import Counter
    from itertools import product

    assert k in (96, 384) and w in (0, 1) and grade in ('score', 'literal')
    columns = {name: i for i, name in enumerate(panel['columns'])}
    fields = {name: i for i, name in enumerate(panel['fields'])}
    counts = Counter()
    joint = Counter({format(i, '04b'): 0 for i in range(16)})
    assert len(panel['examples']) == 1488 and panel['groups'] == 186
    for row in panel['examples']:
        direction = row['slot']
        assert direction in (0, 1)

        def call(tag, field=grade, flip=0):
            side = 0 if tag == 'U0' else direction ^ flip
            return row['values'][fields[field]][columns[f'{k}.{side}.{tag}']]

        def flag(tag):
            return bool(call(tag, 'tie') or call(tag, 'cap'))

        tags = [tag + str(w) for tag in ('U', 'copyU', 'hidecopyU', 'F')]
        u, a, d, f = (call(tag) for tag in tags)
        pattern = f'{u}{a}{d}{f}'
        assert pattern in joint
        joint[pattern] += 1
        counts.update(U=u, A=a, D=d, F=f, reversed=call(tags[1], flip=1))
        counts['visible_only'] += int(a > d)
        counts['masked_only'] += int(d > a)
        counts['clear_changes'] += int(a != d and not flag(tags[1]) and not flag(tags[2]))
        counts['text_changes'] += int(call(tags[1], 'text') != call(tags[2], 'text'))
        counts['masked_vs_U_only'] += int(d > u)
        counts['U_vs_masked_only'] += int(u > d)
        counts['M_C_text'] += int(call('U1', 'text') != call('V0', 'text'))
        x, y = [call(t + str(w)) for t in ('V', 'copyV')]
        counts.update(intact_only=int(x > y), copies_only=int(y > x))
        options = [(0, 1) if flag(tag) else (call(tag),) for tag in tags]
        gaps = [int(v == (0, 1, 0, 0)) - int(v == (1, 0, 1, 1)) for v in product(*options)]
        counts['lo'] += min(gaps)
        counts['hi'] += max(gaps)
    counts['net'] = joint['0100']-joint['1011']
    assert counts['lo'] <= counts['net'] <= counts['hi']
    assert counts['visible_only'] - counts['masked_only'] == counts['A'] - counts['D']
    assert counts['masked_vs_U_only'] - counts['U_vs_masked_only'] == counts['D'] - counts['U']
    assert sum(joint.values()) == 1488
    return dict(counts), dict(joint)


LEVELS = (0, 1, 2, 4, 8, 12, 14, 15, 16)
ACTIONS = [f'{a}{s}' for a in 'UX' for s in LEVELS] + ['V8', 'V14', 'Hard16']


def document_values(responses, count):
    """Average duplicate records before any reference-guided choice."""
    grades = {}
    for action, records in zip(ACTIONS, responses, strict=True):
        assert 1 <= len(records) == count <= 5
        total = 0.0
        for entry in records:
            assert 0 <= entry[0] <= 1
            total += entry[0]
        grades[action] = F(total / count)
    b, m, o, x, t = (grades[k] for k in ('U8', 'U14', 'V14', 'X14', 'Hard16'))
    z = max(grades[k] for k in ACTIONS[:18])
    gain = max(o-b, 0)
    lost = max(o-z, 0)
    assert 0 <= lost <= gain and o-z == lost - max(z-o, 0)
    return (o-b, o-m, o-x, o-t, o-z, 2*lost-gain, gain, lost)


def documents(scan, table, key):
    """Check the selected slots and apply the original input weights."""
    assert table['actions'] == ACTIONS
    sums = [F()] * 8
    mass, n = F(), 0
    for source, output in zip(scan[key], table[key], strict=True):
        assert source['file'] == output['file']
        count = len(source['scores'])
        size = scan['denominators'][source['unit']] if key == 'long' else count
        assert size >= count > 0
        weight = F(1, size)
        for scores, labels, row in zip(source['scores'], source['targets'],
                                       output['records'], strict=True):
            assert len(scores) >= 2 and all(map(isfinite, scores))
            first, second = sorted(range(len(scores)), key=lambda j: (-scores[j], j))[:2]
            assert row['ordered'] == sorted([first, second])
            assert row['winner'] == int(first > second)
            vector = document_values(row['answers'], len(labels))
            sums = [v + weight * x for v, x in zip(sums, vector, strict=True)]
            mass += weight
            n += 1
    assert (len(scan[key]), n) == {'long': (398, 1918), 'external': (121, 475)}[key]
    return [v / mass for v in sums]

def points(values):
    def number(value):
        places = 3 if 0.0005 <= abs(value) < 0.005 else 2
        return f'{value:8.{places}f}'
    return ' '.join(number(float(x*100)) for x in values)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    print('Descriptive estimates. See HISTORIES.md and FETCH.md for uncertainty.')
    print('Receipts. Three gain counts followed by five contrasts in points per 100 requests.')
    print('Reader  Grade     Low High Both    V-copy   Copy-U    Atten    Fresh   Prefix')
    for size in (3, 7):
        key = f'acctrain{size}'
        data = read('receipts/' + key + '.json.gz')
        assert data['name'] == key
        for grade in ('score', 'literal'):
            (low, high, both), values = receipts(data, grade)
            print(f'{size}B      {grade:8} {low:4} {high:4} {both:4} {points(values)}')
    print('Equal weights, 384 sites, parsed amounts. U intact, A copies, D masked, F fresh.')
    print('Reader     U    A    D    F   A/D only   D/U only  0100/1011    signed flag range')
    for size in (3, 7):
        a, b = sources(read(f'receipts/acctrain{size}.json.gz'), 'score')
        print(f"{size}B     " + ' '.join(f"{a[k]:4}" for k in 'UADF') +
              f"   {a['visible_only']:3}/{a['masked_only']:<3}    " +
              f"{a['masked_vs_U_only']:3}/{a['U_vs_masked_only']:<3}     " +
              f"{b['0100']:2}/{b['1011']:<2}       [{a['lo']}, {a['hi']}]")
    print('Documents. Study ANLS in points. Z requires the answer keys.')
    print('Panel           O-B      O-M    O-X14   O-Hard      O-Z     2L-G        G        L')
    scan = read('transfer/physical.json.gz')
    table = read('transfer/fetch-answers.json.gz')
    raw = json.dumps(scan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert sha256(raw).hexdigest() == table['physical']
    for key in ('long', 'external'):
        print(f'{key:10} {points(documents(scan, table, key))}')


if __name__ == '__main__':
    main()
