"""Group only by current question spelling, prior to any access to model outputs."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import comb, lcm
import gzip
import json
from pathlib import Path

LAWS = ('Near', 'Uniform', 'Far')
PANELS = ('double', 'triple', 'window')
DIRECTORY = Path(__file__).resolve().parents[1]/'data'/'arrival'
DEFAULT = DIRECTORY/'text-overlap.json.gz'


def grams(question):
    """Casefold, coalesce the non-alphanumeric runs, then take unpadded triples."""
    if type(question) is not str:
        raise ValueError('one question string required')
    plain = ''.join(t if t.isalnum() else ' ' for t in question.casefold())
    x = ' '.join(plain.split())
    return {x[i:i+3] for i in range(len(x)-2)} if len(x) >= 3 else ({x} if x else set())


def encode(questions):
    """Keep two counts per pair. Text and token identities do not enter the archive."""
    vectors = [grams(t) for t in questions]
    return [[len(a & b), len(a | b)] for a, b in combinations(vectors, 2)]


def splits(a, b, c, d):
    return (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c)))


def plan(n, overlap):
    """Integrate random blocks, all tied matchings, the residual pair and the singleton."""
    if type(n) is not int or n < 1 or len(overlap) != comb(n, 2):
        raise ValueError('one edge per unordered pair required')
    edges = tuple(combinations(range(n), 2))
    values = {}
    for ij, (x, y) in zip(edges, overlap, strict=True):
        if not (type(x) is int and type(y) is int and 0 <= x <= y):
            raise ValueError('inconsistent intersection or union')
        values[ij] = Fraction(x, y or 1)
    full, extra = divmod(n, 4)
    sets = comb(n, 4)
    den = lcm(n, 6*(sets or 1), len(edges) or 1)
    num = {k: [[0]*n for _ in range(n)] for k in LAWS}
    # Each particular unordered pair has equal chance to be the leftover pair.
    rest = den//len(edges) if extra >= 2 else 0
    for grid in num.values():
        for i, j in edges:
            grid[i][j] = grid[j][i] = rest
    varied = flat = 0
    tie = {k: [0]*3 for k in ('Near', 'Far')}
    for group in combinations(range(n), 4):
        opts = splits(*group)
        scores = [values[e]+values[f] for e, f in opts]
        if min(scores) == max(scores):
            flat += 1
        else:
            varied += 1
        for label, target in zip(LAWS, (max(scores), None, min(scores)), strict=True):
            valid = [t for t, s in enumerate(scores) if target is None or s == target]
            if target is not None:
                tie[label][len(valid)-1] += 1
            factor, rem = divmod(full*den, sets*len(valid))
            assert rem == 0
            mat = num[label]
            for t in valid:
                for i, j in opts[t]:
                    mat[i][j] += factor
                    mat[j][i] += factor
    assert flat+varied == sets and all(sum(x) == sets for x in tie.values())
    solo = den*(n % 2)//n
    for k, grid in num.items():
        assert all(row[i] == 0 and sum(row) == den-solo for i, row in enumerate(grid))
        assert all(grid[i][j] == grid[j][i] and 0 <= grid[i][j] <= den for i, j in edges)
        if k == 'Uniform' or not varied:
            assert all(grid[i][j]*(n-1) == den-solo for i, j in edges)
    assert bool(varied) == (num['Near'] != num['Far'])
    if n < 4:
        assert not varied and num['Near'] == num['Uniform'] == num['Far']
    return dict(n=n, denominator=den, singleton=solo, numerators=num, four_sets=sets,
                tied=tie, flat=flat, varied_sets=varied, varied=bool(varied))


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def prepared(panel, path=DEFAULT):
    obj = json.loads(gzip.decompress(Path(path).read_bytes()))
    assert set(obj) == {'version', 'panels'} and obj['version'] == 1
    assert set(obj['panels']) == set(PANELS) and panel in PANELS
    info = obj['panels'][panel]
    assert set(info) == {'order', 'blocks'} and len(info['order']) == 64
    assert len(info['blocks']) == {'double': 184, 'triple': 80, 'window': 119}[panel]
    blocks = []
    for k, b in enumerate(info['blocks']):
        assert set(b) == {'case', 'n', 'counts'} and b['case'] == k
        assert b['n'] == 4 if panel == 'window' else b['n'] <= (17 if panel == 'double' else 11)
        blocks.append(plan(b['n'], b['counts']))
    return dict(order=info['order'], inputs=digest(info), schedules=digest(blocks), blocks=blocks)


def lock(path=DEFAULT):
    return {panel: {k: v for k, v in prepared(panel, path).items() if k != 'blocks'}
            for panel in PANELS}


if __name__ == '__main__':
    print(json.dumps(lock(), sort_keys=True, indent=2))
