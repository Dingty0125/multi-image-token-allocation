"""Check that all anonymous preview files still match the same ordered export."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"data"

FILES=('preview/pweval3.json.gz','limits/kdeval3.json.gz','limits/kdeval7.json.gz',
       'execution/paeval3.json.gz','execution/ptdev3.json.gz','execution/repeats.json.gz')
SEAL='execution/preview-order.json.gz'


def digest(record):
    return sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check(root):
    record=read(root/SEAL)
    if record['version']!=1 or set(record['ordered'])!=set(FILES):
        raise ValueError('unexpected export record')
    for name in FILES:
        if digest(read(root/name))!=record['ordered'][name]:
            raise ValueError('ordered export differs for '+name)
    return record


def report(root):
    from . import execution,preview_width,repeats
    if not __debug__:
        raise RuntimeError('enable assertions to run the numerical checks')
    first=check(root)
    result=dict(preview=preview_width.report(root),single=execution.report(root/FILES[3]),
                timing=execution.report(root/FILES[4]),repeats=repeats.report(root))
    if first!=check(root):
        raise ValueError('different input sets during replay')
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT)
    args=parser.parse_args()
    print(json.dumps(report(args.data),indent=2,allow_nan=False))

