"""Supply only preview scores to a separate copy of the selector and check its plan."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from analysis.choices import decide
from rerun.fetch.fetch_design import select

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RECORDED = ROOT / 'data' / 'decision-digests.json'
PANELS = {'photos': 'pheval3', 'test': 'pceval3', 'receipts': 'rktrain3', 'pages': 'pages'}
ORDER = ('long', 'external')
EXPECTED = {'photos': 1088, 'test': 288, 'receipts': 1488,
            'pages': 834, 'long': 1918, 'external': 475}


def read(name, root=DATA):
    with gzip.open(root / (name + '.json.gz'), 'rt', encoding='utf8') as f:
        return json.load(f)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def strip(cues, pages, scans):
    """Project the archived displays to ordered vectors with no IDs or target fields."""
    payload = {k: cues[v] for k, v in PANELS.items() if k != 'pages'}
    payload['pages'] = pages
    for k in ORDER:
        payload[k] = [display['scores'] for display in scans[k]]
    return payload


def payload(root=DATA):
    return strip(read('cue_scores', root), read('preview', root),
                 read('transfer/physical', root))


def isolated(scores):
    """Give the child one source file, isolated Python, an empty environment and stdin."""
    with TemporaryDirectory() as name:
        folder = Path(name)
        source = folder / 'preview_only.py'
        source.write_bytes((ROOT / source.name).read_bytes())
        raw = subprocess.check_output([sys.executable, '-IBS', source.name],
                                      cwd=folder, env={}, input=encode(scores), timeout=60)
        assert list(folder.iterdir()) == [source]
    return json.loads(raw)


def measure(scores, plan, root=DATA):
    """Check independently against the original decision routines before opening grades."""
    assert set(plan) == set(EXPECTED)
    prior = decide(root)
    counts, displays = {}, {}
    for name, key in PANELS.items():
        assert plan[name] == prior[key][0]
        counts[name] = len(plan[name])
    for name in ORDER:
        displays[name] = len(plan[name])
        count = 0
        for display, stored in zip(scores[name], plan[name], strict=True):
            winners = []
            for row, triple in zip(display, stored['pairs'], strict=True):
                order, pair, winner = select(row)
                assert triple == [*pair, winner] and pair[winner] == order[0]
                winners.append(order[0])
                count += 1
            # A separate tally, with lower slot indices winning ties.
            assert stored['plurality'] == max(range(len(display[0])), key=winners.count)
        counts[name] = count
    assert counts == EXPECTED and displays == dict(long=398, external=121)
    return dict(requests=counts, total=sum(counts.values()), displays=displays,
                selector=sha256((ROOT / 'preview_only.py').read_bytes()).hexdigest(),
                scores=sha256(encode(scores)).hexdigest(),
                plans={k: sha256(encode(v)).hexdigest() for k, v in plan.items()},
                joint=sha256(encode(plan)).hexdigest())

def compare_readings(plan, root=DATA):
    """Open the records only after matching all the precomputed digests."""
    checked = {}
    for size in ('3', '7'):
        for name, prefix in (('photos', 'rates/kheval'), ('test', 'rates/kceval'),
                             ('receipts', 'receipts/rktrain'), ('pages', 'rates/kdeval'),
                             ('receipts', 'receipts/acctrain')):
            source = prefix + size
            rows = read(source, root)['examples']
            assert plan[name] == [r['slot'] for r in rows], source
            checked[source] = len(rows)
    rows = read('receipts/oitrain3', root)['examples']
    assert plan['receipts'] == [r['slot'] for r in rows], 'receipts/oitrain3'
    checked['receipts/oitrain3'] = len(rows)
    for source in ('page_onset/poeval7', 'page_onset/poevals',
                   'neutral_page/npeval7', 'neutral_page/npevals',
                   'hard_page/hpeval7', 'hard_page/hpevals'):
        rows = read(source, root)['examples']
        assert plan['pages'] == [r['slot'] for r in rows], source
        checked[source] = len(rows)
    table = read('transfer/fetch-answers', root)
    for name in ORDER:
        rows = table[name]
        count = 0
        for display, panel in zip(plan[name], rows, strict=True):
            observed = [[*r['ordered'], r['winner']] for r in panel['records']]
            assert display['pairs'] == observed
            count += len(observed)
        checked[name] = count
    return checked


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--scores', action='store_true', help='print the numbers passed to the child')
    mode.add_argument('--readings', action='store_true', help='also compare choices with completed readings')
    args = parser.parse_args()
    scores = payload()
    if args.scores:
        print(encode(scores).decode())
        return
    plan = isolated(scores)
    report = measure(scores, plan)
    assert report == json.loads(RECORDED.read_bytes()), 'decision digest mismatch'
    if args.readings:
        report['matched'] = compare_readings(plan)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
