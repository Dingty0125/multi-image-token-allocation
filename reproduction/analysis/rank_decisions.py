"""Keep a signed decision only if the original and the observed and adverse joint limits agree."""
import argparse,json
from pathlib import Path
from . import mixed,ri,display,rank_sensitivity as stress


def direction(rec):
    assert ('sim_lo' in rec)==('sim_hi' in rec)
    if 'sim_lo' not in rec:return 0
    assert rec['sim_lo']<=rec['est']<=rec['sim_hi']
    return int(rec['sim_lo']>0)-int(rec['sim_hi']<0)


def intersection(x,y):
    assert x in (-1,0,1) and y in (-1,0,1)
    return x if x==y else 0


def check(rows,src,kind):
    assert set(rows)==set(src['simultaneous'])==set(src['scores'])
    original={}
    kept={}
    for k,v in rows.items():
        rec=src['scores'][k]
        assert v['observed']['est']==rec['est']
        nets=[v[t]['net'] for t in stress.FIELDS]
        if kind in ('direct','source'):
            assert nets==[rec['net_count'],*src['unstable_net'][k]]
        else:
            assert nets==[rec[t] for t in ('net','worst','best')]
        assert v['robust'] in (0,v['direction'])
        original[k]=direction(rec)
        kept[k]=intersection(original[k],v['robust'])
    return original,kept


def flags(kind,signs):
    """Reuse each family's exact rules, with the supplied sign replacing the original test."""
    if kind=='display':
        return {k[:-5]:v>0 for k,v in signs.items() if k.endswith('.P-U1')}
    proxies={k:dict(sim_lo=v,sim_hi=v)
             for k,v in signs.items()}
    if kind in ('direct','source'):return mixed.decisions(proxies,kind)
    assert kind in ('ordinary','word','split')
    return ri.flags(kind,proxies)


def attach(x,refs):
    """refs(grade,kind) supplies the corresponding original family with its own decision."""
    assert set(x['by_grade'])=={'score','exact'} and x['tests']==608
    out={}
    for grade,sections in x['by_grade'].items():
        assert {k:len(v) for k,v in sections.items()}==stress.SIZES
        by_kind={}
        for kind,rows in sections.items():
            src=refs(grade,kind)
            before,after=check(rows,src,kind)
            assert flags(kind,before)==src['above_common' if kind=='display' else 'decisions']
            by_kind[kind]=dict(original=before,retained=after,decisions=flags(kind,after))
        out[grade]=by_kind
    both={}
    for kind in stress.SIZES:
        a,b=(out[g][kind]['retained'] for g in ('score','exact'))
        assert a.keys()==b.keys()
        same={k:intersection(a[k],b[k]) for k in a}
        both[kind]=dict(retained=same,decisions=flags(kind,same))
    out['both']=both
    return dict(**x,support=out)


def run(folder=None):
    hist=mixed.evaluate(folder)
    literal=ri.evaluate(folder)
    wide=display.report(folder)
    def reference(grade,kind):
        if kind=='display':return wide[grade]
        return (hist if kind in ('direct','source') else literal)[grade][kind]
    return attach(stress.run(folder),reference)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    print(json.dumps(run(p.parse_args().data),indent=2,allow_nan=False))
