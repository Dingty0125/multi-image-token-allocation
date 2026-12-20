"""The selected image number as a language control and the effect on opposing requests."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from statistics import fmean
from .grids import DATA as GRID, load as grid, table

DATA = GRID.parent/'advice'
FAMILY = ('IM-I','IC-I','IO-I','IO-IM','IM-IC','M-I','O-I','SM-I',
          'IM-opposed','IO-opposed','M-opposed','O-opposed','V.M','V.I','V.M-I','V.IM-I')
LEVELS = ('req','pair','both','all')
PAIRS = tuple('pair.'+k for k in ('M-B','C-B','O-B','M-C','O-M','X-Y','time'))+(
    'both.M-B','both.M-C','all.M-B','all.M-C')
STATES = ('target','other','neither')
CLASSES = ('text->slot','text->label','advice->label','key+d->label','key+d->slot',
           'bare->label','key+slot->label','key+advice->label')


def load(path):
    x=json.loads(gzip.decompress(path.read_bytes()))
    assert x['name']+'.json.gz'==path.name
    assert len(x['rows'])==8*(136 if x['name'][1]=='h' else 36)
    for j,r in enumerate(x['rows']):
        assert (r['group'],r['display'],r['iteration'])==(j//8,(j//4)%2,j%4)
        assert r['d'] in (0,1) and r['slot']==r['display']^(j%2)^((j//2)%2)
        assert len(r['ordinals'])==2
        for arm in r['ordinals']+[r['rival']]:
            assert len(arm)==9 and set(arm)<={0,1}
        assert all(a+b<=1 for a,b in zip(r['ordinals'][r['d']],r['rival'],strict=True))
    return x


def ceiling(rows, mapping):
    """Best empirical grade among deterministic maps of the indicated text or metadata."""
    fields,target=mapping.replace('key','group').split('->')
    buckets=defaultdict(Counter)
    for r in rows:
        buckets[tuple(r[k] for k in fields.split('+'))][r[target]]+=1
    return dict(correct=sum(max(z.values()) for z in buckets.values()),total=len(rows),
                classes=len(buckets),unique_target=sum(len(z)==1 for z in buckets.values()),
                split_half=sum(len(z)==2 and len(set(z.values()))==1 for z in buckets.values()))


def transition(r):
    letters=[]
    d=r['d']
    for k in ('B','M'):
        a,b=[table(g,d)[k] for g in (r['ordinals'][d],r['rival'])]
        assert a+b<=1
        letters.append(STATES[0 if a else 1 if b else 2])
    return '->'.join(letters)


def language(records):
    return dict(empirical={k:ceiling(records,k) for k in CLASSES},
                transitions=dict(Counter(transition(r) for r in records)))


def effects(g, r):
    assert (g['group'],g['display'],g['iteration'],g['slot'],g['annotated'])==(
        r['group'],r['display'],r['iteration'],r['d'],r['slot'])
    d=r['d']
    assert r['ordinals'][d]==g['ordinal']
    out={'hit':int(r['slot']==d),'tie':r['tie']}
    for prefix in ('','I','S'):
        def read(h):
            return (g['score'] if not prefix else
                    g['bare'] if prefix=='S' else r['ordinals'][h])
        main=table(read(d),d)
        reverse=table(read(1-d),1-d)
        for k in 'BMCO':
            name=(prefix or 'B') if k=='B' else prefix+k
            out[name]=main[k]
            out['V.'+name]=(main[k]-reverse[k])/2
            if prefix!='S' and k in 'MO':
                out[name+'-opposed']=main[k]-table(read(d),1-d)[k]
    for term in FAMILY:
        if term not in out:
            a,b=term.split('-')
            out[term]=out[a]-out[('V.' if a.startswith('V.') else '')+b]
    return out


def levels(values):
    """Collapse noun and polarity successively under both display orders."""
    assert len(values)==8 and set(values)<={0,1}
    pair=[min(values[j:j+2]) for j in range(0,8,2)]
    both=[min(pair[j],pair[j+2]) for j in range(2)]
    return dict(req=values,pair=pair,both=both,all=[min(both)])


def complete(rows, columns):
    cells=defaultdict(list)
    for r in rows:
        d=r['slot']
        for col,prefix in (('score',''),('exact','strict.'),('whole_prefix','p.')):
            t=table(r[col],d)
            for k in 'BMCOXY':
                cells[prefix+k].append(t[k])
        cells['ordinal'].append(r['ordinal'][4])
        cells['det'].append(int(d==r['annotated']))
        for k,y in zip(columns,r['baseline'],strict=True):
            if k in ('dense','balanced','hard'):
                cells['balance384' if k=='balanced' else k].append(y)
    states={k:levels(x) for k,x in cells.items()}
    scores={}
    patterns={}
    for level in LEVELS:
        for key,v in states.items():
            scores[level+'.'+key]=fmean(v[level])
        for tag in ('','strict.','p.'):
            pref=level+'.'+tag
            for c in ('M-B','C-B','O-B','M-C','O-M','X-Y'):
                scores[pref+c]=scores[pref+c[0]]-scores[pref+c[-1]]
        scores[level+'.time']=scores[level+'.M-C']-scores[level+'.p.M-C']
        bits=zip(*(states[k][level] for k in 'BCMO'),strict=True)
        patterns[level]=Counter(''.join(map(str,map(int,row))) for row in bits)
    return scores,patterns


def aggregate(examples):
    return {k:fmean(r[k] for r in examples) for k in examples[0]}


def report(data, base, uncertainty=False):
    assert data['name']==base['name']
    requests=[effects(x,y) for x,y in zip(base['examples'],data['rows'],strict=True)]
    means,dual=[],[]
    counts={level:Counter({f'{j:04b}':0 for j in range(16)}) for level in LEVELS}
    for i in range(0,len(requests),8):
        means.append(aggregate(requests[i:i+8]))
        stats,patterns=complete(base['examples'][i:i+8],base['columns'])
        dual.append(stats)
        for level,pattern in patterns.items():
            counts[level].update(pattern)
    result=dict(advice=aggregate(means),paired=aggregate(dual),patterns=counts,language=language(data['rows']))
    for flag,tag in [(1,'hit'),(0,'miss')]:
        group=[y for y in requests if y['hit']==flag]
        if group:
            result[tag]=dict(n=len(group),pooled=aggregate(group))
    if uncertainty:
        import numpy as np
        from .inference import analyze_matrix
        for name, rows, family in [('decision',means,FAMILY),('joint',dual,PAIRS)]:
            matrix=np.asarray([[r[k] for k in family] for r in rows])
            result[name]=analyze_matrix(family,matrix,exact=name=='joint')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--intervals',action='store_true')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    results={}
    for path in sorted(DATA.glob('*.json.gz')):
        r=report(load(path),grid(GRID/path.name),args.intervals)
        results[path.name.split('.')[0]]=r
    if args.json:
        print(json.dumps(results,indent=2,allow_nan=False))
        return
    for key,r in results.items():
        print(key,'Predicted ordinal, original question suffix')
        for section,keys in [('advice',('hit','I','IM','IC','IO','IM-I','IO-IM')),
                              ('paired',('pair.B','pair.M','pair.C','pair.O','pair.hard'))]:
            for k in keys:
                print(f"{k:18} {100*r[section][k]:6.2f}")
        print('Empirical ceilings using only the specified inputs')
        for k,t in r['language']['empirical'].items():
            print(f"{k:18} {t['correct']} / {t['total']}")


if __name__=='__main__':
    main()
