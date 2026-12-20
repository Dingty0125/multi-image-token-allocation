"""Individual changes in which intervention answers correctly on the same receipt request."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from . import rates, receipt_rates

PATH = receipt_rates.DATA.parent / 'switches'
DIRECTIONS = (-1, 0, 1)
SETS = ('all', 'same', 'gain_end', 'gain_widths', 'same_text_end', 'same_text_widths')


def cell_bounds(left, right, n):
    """Sharp bounds for one intersection with only its two marginal counts."""
    if not 0 <= min(left,right) <= max(left,right) <= n:
        raise ValueError((left,right,n))
    return [max(0, left+right-n), min(left,right)]


def table(values):
    """Rows correspond to the low endpoint. Columns correspond to the high endpoint."""
    cnt = Counter(values)
    if not all(i in DIRECTIONS and j in DIRECTIONS for i,j in cnt):
        raise ValueError('signs required')
    n = sum(cnt.values())
    mat = [[cnt[i,j] for j in DIRECTIONS] for i in DIRECTIONS]
    def bound(i,j):
        return cell_bounds(sum(mat[i]),sum(r[j] for r in mat),n)
    up = cnt[-1,1]
    down = cnt[1,-1]
    one = cnt[0,1]+cnt[-1,0]-cnt[0,-1]-cnt[1,0]
    delta = sum((j-i)*v for (i,j),v in cnt.items())
    assert delta == 2*(up-down)+one
    return dict(n=n,matrix=mat,toward_M=up,toward_C=down,bound_M=bound(0,2),
                bound_C=bound(2,0),net_strict=2*(up-down),net_tie=one,delta=delta)


def classify(grades, traces):
    """Each ordinary arm keeps its own identity. The two arms need not agree."""
    if len(grades) != 4 or len(traces) != 4:
        raise ValueError('expected all four widths')
    q = (0,3)
    full = (0,1,2,3)
    def gain_range(steps):
        return all(grades[k] == (0,1) for k in steps)
    def identical(steps):
        return len({traces[k] for k in steps}) == 1
    return [True,grades[0] == grades[3],gain_range(q),gain_range(full),
            gain_range(q) and identical(q),gain_range(full) and identical(full)]


def read(key, root=PATH):
    if key not in ('rktrain3','rktrain7'):
        raise KeyError(key)
    obj = json.loads(gzip.decompress((root/(key+'.json.gz')).read_bytes()))
    assert obj['name']==key and obj['levels']==list(rates.RATES)
    assert len(obj['vectors'])==1488
    for i,r in enumerate(obj['vectors']):
        assert (r['group'], r['display'], r['prompt']) == (i//8,i//4%2,i%4)
        assert r['slot'] in (0,1)
        assert len(r['traces'])==7 and all(len(t)==2 for t in r['traces'])
        for col in zip(*r['traces'],strict=True):
            assert all(type(v) is int and 0 <= v <= j for j,v in enumerate(col))
            assert list(dict.fromkeys(col)) == list(range(len(set(col))))
    return obj


def summarize(data, trace, metric, total):
    if total not in ('native','fixed') or metric not in ('score','exact'):
        raise ValueError((metric,total))
    assert data['name']==trace['name'] and data['rates']==trace['levels']
    tags = ('n1','n2','n3','n4') if total=='native' else ('f1','f2','f3','n4')
    idx = [rates.RATES.index(k) for k in tags]
    buckets = {s:[] for s in SETS}
    for row,e in zip(data['examples'],trace['vectors'],strict=True):
        assert all(row[k]==e[k] for k in ('group','display','prompt','slot'))
        effects = dict(rates.row_effects(row,metric))
        d0,d1 = (int(effects[k+'.M-C']) for k in (tags[0],tags[-1]))
        ordinary = [(effects[k+'.B'],effects[k+'.O']) for k in tags]
        strings = [tuple(e['traces'][k]) for k in idx]
        for j,a in enumerate(strings):
            for k,b in enumerate(strings[:j]):
                for h in (0,1):
                    if a[h]==b[h]:
                        assert ordinary[j][h]==ordinary[k][h]
        for s,keep in zip(SETS,classify(ordinary,strings),strict=True):
            if keep:
                buckets[s].append((row['group'],d0,d1))
    out = {}
    for s,values in buckets.items():
        x = table((a,b) for _,a,b in values)
        sets = defaultdict(set)
        by_pair = defaultdict(list)
        for g,a,b in values:
            by_pair[g].append((a,b))
            if (a,b)==(-1,1):
                sets['M'].add(g)
            if (a,b)==(1,-1):
                sets['C'].add(g)
        x.update(groups=len(by_pair),any_M=len(sets['M']),any_C=len(sets['C']),
                 any_either=len(sets['M'] | sets['C']),any_both=len(sets['M'] & sets['C']))
        if s=='all':
            def sign(t):
                return (t>0)-(t<0)
            assert len(by_pair)==186 and all(len(v)==8 for v in by_pair.values())
            pairs = table(tuple(sign(sum(t)) for t in zip(*v,strict=True)) for v in by_pair.values())
            x['pair_signs'] = pairs
        out[s] = x
    return out


def report(key):
    src = receipt_rates.read(receipt_rates.DATA / (key+'.json.gz'))
    traces = read(key)
    return {field:{t:summarize(src,traces,field,t) for t in ('fixed','native')}
            for field in ('score','exact')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key', choices=['rktrain3','rktrain7'])
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    results=report(a.key)
    if a.full:
        print(json.dumps(results,allow_nan=False))
    else:
        for field,versions in results.items():
            for version,cuts in versions.items():
                print(a.key,field,version,'pair signs',cuts['all']['pair_signs']['matrix'])
                print('set n groups toward_M toward_C any_M any_C net_strict net_tie delta')
                for k,v in cuts.items():
                    print(k,*[v[t] for t in ('n','groups','toward_M','toward_C','any_M','any_C',
                                             'net_strict','net_tie','delta')])
