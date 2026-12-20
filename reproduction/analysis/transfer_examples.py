"""Reproduce the two fifteen-gallery comparisons in TRANSFER.md including their own witnesses."""
from argparse import ArgumentParser
import json
from . import transfer_data as d
from . import transfer_bounds as a


def example(name):
    book={}
    value=a.single(d.synthetic(name),('J','J0'),book,labels=True)
    assert all(a.digest(entry)==key for key,entry in book.items())
    return value,book


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=('A','B'))
    parser.add_argument('--record')
    args=parser.parse_args()
    value,records=example(args.name)
    print(json.dumps(records[args.record] if args.record else value,indent=2,allow_nan=False))
