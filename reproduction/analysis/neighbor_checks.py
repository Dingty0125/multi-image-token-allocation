"""Persistent audit of the historical execution drift and all policy-specific ties."""
from pathlib import Path
from . import neighbor as n
from . import all_counts as a
import argparse
import json


def details(folder=n.DATA.parent):
    examples={}
    for tag in ('neighbor','joint'):
        data=n.load(folder/(tag+'.json.gz'))
        full=n.report(data)
        orders=[]
        for row,z in zip(data['orders'],full['orders'],strict=True):
            counts={}
            for policy,item in row['replay'].items():
                counts[policy]={}
                for path,cells in item['curves'].items():
                    ties=[k for k,x in enumerate(cells) if x[5]==0]
                    assert len(ties)==z['curve'][path]['any_tie']
                    counts[policy][path]=dict(ties=ties,affected_ties=sorted(set(ties)&set(n.CUTS)))
            after={}
            for name,v in row['historical'].items():
                split=v['split']
                assert len(split)==4
                for x in split+v['plain']:n.validate(x)
                after[name]=dict(grades=[x[1] for x in split],sign=split[1][1]-split[3][1],
                                 first_gaps=[x[4] for x in split],minima=[x[5] for x in split])
            orders.append(dict(history_single=after,curves=counts))
        examples[tag]=orders
    a0,b0=examples.values()
    assert all(x['history_single']==y['history_single'] for x,y in zip(a0,b0,strict=True))
    layers=n.load(folder/a.FULL.name)
    counter={}
    for k in layers:
        rows=[]
        for block in k['orders']:
            checks=[]
            for r in block:
                if sum(r['counts']) not in (96,192,288,384):continue
                comparisons=dict(paired=r['paired'],**r['extra'])
                checks.append(dict(counts=r['counts'],modes={b:dict(
                    different=len({x[0] for x in t})>1,gaps=[x[5] for x in t]) for b,t in comparisons.items()}))
            assert len(checks)==7
            rows.append(checks)
        counter[k['source']]=rows
    return dict(replays=examples,primary_widths=counter)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=n.DATA.parent)
    print(json.dumps(details(p.parse_args().folder),indent=2))
