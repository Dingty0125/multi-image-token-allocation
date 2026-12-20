"""Verify the matched orientation profiles, a constructive reversal and an impossibility bound."""
from argparse import ArgumentParser
import json
from pathlib import Path
from . import order_types as typed

FILE = 'order-prices.json'


def examine(root=typed.data.DATA):
    result = typed.study(typed.read(root),json.loads((root/FILE).read_bytes()))
    return typed.score.floating(result),result


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=typed.data.DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--exact',type=Path)
    args = p.parse_args()
    summary,result = examine(args.data)
    if args.exact:
        with args.exact.open('xb') as f:f.write(typed.data.packed(result))
    text = json.dumps(summary,allow_nan=False,indent=2)
    if args.out:
        with args.out.open('x') as f:f.write(text+'\n')
    else:print(text)


if __name__=='__main__':main()
