"""Count overlapping strict receipt switches. The individual illustration is post-selected."""
from argparse import ArgumentParser
from collections import Counter
import json
from . import competitors,receipt_rates,rates,rate_limits,strength,switches
from .assignment import SCHEDULES

CASE=50*8+7
LABELS=('forward','reverse','other')


def label(lo,hi):
    if lo<0<hi:return 'forward'
    if hi<0<lo:return 'reverse'
    return 'other'


def count(a,b):
    assert len(a)==len(b)>0 and set(a+b)<=set(LABELS)
    freq=Counter(zip(a,b,strict=True))
    matrix=[[freq[u,w] for w in LABELS] for u in LABELS]
    out=dict(matrix=matrix,n=len(a))
    for i,name in enumerate(LABELS[:2]):
        left=sum(matrix[i])
        right=sum(z[i] for z in matrix)
        lo,hi=switches.cell_bounds(left,right,len(a))
        assert lo<=matrix[i][i]<=hi
        out[name]=dict(both=matrix[i][i],bounds=[lo,hi],first=left,second=right)
    return out


def data(model):
    assert model in (3,7)
    key='rktrain'+str(model)
    grades=receipt_rates.read(receipt_rates.DATA/(key+'.json.gz'))
    order=switches.read(key)
    rival=competitors.read(competitors.DATA/(key+'.json.gz'))
    categories={8*r['group']+r['position']:r for r in rival['rows']}
    return grades,order,categories


def single(v,metric,mode):
    raw,trace,other=v
    entries=[]
    pairs=[]
    state=[]
    tags=SCHEDULES[mode]
    for i,(r,t) in enumerate(zip(raw['examples'],trace['vectors'],strict=True)):
        assert all(r[k]==t[k] for k in ('group','slot','display','prompt'))
        d=r['slot']
        indices=[[rate_limits.lookup(z,a,d) for a in 'BMCO'] for z in tags]
        scores=[[r[metric][j] for j in col] for col in indices]
        clean=not any(r[f][j] for c in (indices[0],indices[-1]) for j in c for f in ('tie','cap'))
        ordinary=[(b,o) for b,_,_,o in scores]
        identities=[tuple(t['traces'][rates.RATES.index(z)]) for z in tags]
        conditions=switches.classify(ordinary,identities)
        x,y=(s[1]-s[2] for s in (scores[0],scores[-1]))
        state.append((x,y))
        if i%8==7:
            pairs.append(label(sum(j for j,_ in state),sum(j for _,j in state)))
            state=[]
        text=[]
        if i in other:
            rec=other[i]
            assert (rec['pick'],rec['source'])==(d,r['annotated'])
            for z,(_,m,c,_) in zip(tags,scores,strict=True):
                a=2*rates.RATES.index(z)
                u=rec[metric][a:a+2]
                assert (int(u[0]=='T'),int(u[1]=='T'))==(m,c)
                text.append(u)
        else:
            assert r['same_total']
        entries.append(dict(label=label(x,y),clean=clean,correct=scores,MC=text,
                            conditions=dict(zip(switches.SETS,conditions,strict=True))))
    other=switches.summarize(raw,trace,metric,mode)['all']
    assert not state
    names=[x['label'] for x in entries]
    for cls,name in zip(LABELS[:2],('toward_M','toward_C'),strict=True):
        assert names.count(cls)==other[name] and pairs.count(cls)==other['pair_signs'][name]
    return names,pairs,entries


def agreement(inputs,metric,mode):
    for u,v in zip(inputs[0][0]['examples'],inputs[1][0]['examples'],strict=True):
        assert all(u[k]==v[k] for k in ('slot','annotated','display','prompt','group','same_total'))
    (x,p,a),(y,q,b)=[single(v,metric,mode) for v in inputs]
    requests=count(x,y)
    pairs=count(p,q)
    switches_by_kind={}
    for cls in LABELS[:2]:
        cases=[j for j,(k,l) in enumerate(zip(x,y,strict=True)) if k==l==cls]
        assert len(cases)==requests[cls]['both']
        summary={}
        for setting in switches.SETS:
            use=[j for j in cases if a[j]['conditions'][setting] and b[j]['conditions'][setting]]
            clean=[j for j in use if a[j]['clean'] and b[j]['clean']]
            summary[setting]=dict(requests=len(use),pairs=len({j//8 for j in use}),
                                  unflagged=len(clean),unflagged_pairs=len({j//8 for j in clean}))
            if cls=='forward' and setting=='gain_end' and mode=='fixed' and metric=='score':
                assert use==[CASE]
        switches_by_kind[cls]=summary
    return dict(requests=requests,pairs=pairs,conditioned=switches_by_kind,
                illustration={str(m):cells[CASE] for m,cells in [(3,a),(7,b)]})


def repeat(reader):
    full=strength.read(strength.DATA/('skytrain'+str(reader)+'.json.gz'))
    x=full['examples'][CASE]
    old=data(reader)[0]['examples'][CASE]
    assert all(x[k]==old[k] for k in ('slot','annotated','display','prompt','group','same_total'))
    columns=full['columns']
    result={}
    for t in ('f1','n1','n4'):
        off=[columns.index(t+'.B')]+[columns.index(t+'.'+k+'14.'+str(x['slot'])) for k in 'MCO']
        r={name:[x[name][j] for j in off] for name in ('score','exact','cap','tie','any_tie')}
        for name in ('score','exact'):
            before=[old[name][rate_limits.lookup(t,arm,x['slot'])] for arm in 'BMCO']
            r['old_'+name]=before
            for col,u,v in zip(off,r[name],before,strict=True):
                assert int(u!=v)==x['drift'][name][full['overlap'].index(columns[col])]
        result[t]=r
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--repeat',type=int,choices=(3,7))
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    if args.repeat:
        print(json.dumps(repeat(args.repeat),allow_nan=False))
        return
    inputs=[data(m) for m in (3,7)]
    results={}
    for field in ('score','exact'):
        for mode in SCHEDULES:
            z=agreement(inputs,field,mode)
            results[field+'.'+mode]=z
            if not args.full:print(field,mode,z['requests'],z['pairs'],z['conditioned']['forward'])
    if args.full:
        print(json.dumps(results,allow_nan=False))


if __name__=='__main__':
    main()
