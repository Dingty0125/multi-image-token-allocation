"""Across releases, do evidence identifiers still rule out majority transfer at 80%?"""
from fractions import Fraction as F
import argparse,json
from . import transfer_bounds as a
from . import transfer_data as d

FILE=d.DATA/'versions.json.gz'
BOOK=d.DATA/'versions-witness.json.gz'


def read():
    return d.arrivals.known.pages.link.read(FILE)


def tolerance(p,expected):
    # f=4/5. Require strict p > 1-f/2 or strict p < (3f-2)/2 after relabeling.
    threshold=(1-d.FLOOR/2) if expected=='positive' else (3*d.FLOOR-2)/2
    assert expected in ('positive','negative')
    dist=(p-threshold) if expected=='positive' else (threshold-p)
    return dict(cutoff=a.number(threshold),direction=expected,
                delta=a.number(max(F(0),dist/2)),strict=dist>0)


def run():
    full=read()
    out={};book={};limits={}
    for key in ('hf','github','revised'):
        out[key]={}
        for sample in ('all','issue','index'):
            src=full['panels'][key][sample]
            out[key][sample]=a.labels('external',src,book)
            item=out[key][sample]['variants']['original.null']
            limits[key+'.'+sample]=tolerance(F(item['p']['exact']),'negative')
    base=d.arrivals.known.pages.link.read(d.DATA/'annotations.json.gz')['panels']
    assert base['external']==full['panels']['hf']['all']
    assert base['external_sub']==full['panels']['hf']['index']
    for panel in ('double','triple','long'):
        p=d.table(base[panel])[2]
        limits[panel]=dict(tolerance(p,'positive'),p=a.number(p))
    confirmed=out['revised']['all']['relaxed']=='negative'
    return dict(panels=out,limits=limits,confirmed=confirmed,
                **{k:z for k,z in full.items() if k!='panels'}),book


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record')
    flags=p.parse_args()
    report,book=run()
    assert book==d.arrivals.known.pages.link.read(BOOK)
    print(json.dumps(book[flags.record] if flags.record else report,indent=2,allow_nan=False))
