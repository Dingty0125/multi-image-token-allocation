"""Matched gain comparisons against finite, answer-informed alternatives."""
from itertools import product
import json
import numpy as np
from . import response_totals as totals
from .response_totals import obs,rates,strength,layouts

CHOICES=(2,3,9)
SCHEDULES=('fixed','native')
AXES=('M','C')


def compare(b,o,m,c,mask,free):
    """An event is forced only if it holds for every regrading of the free cells.

    The first column of each input matrix is the selected action. The baseline
    is treated separately because both comparison sets include it.
    """
    assert b.shape==o.shape==(len(m),) and len(c)==len(b)
    assert m.ndim==2 and m.shape==c.shape and m.shape[1] in (1,2,8)
    assert mask.shape==(len(b),2+m.shape[1]+c.shape[1])
    blocks=[np.stack([b,o],axis=1),m,c]
    x=np.concatenate(blocks,axis=1)
    assert set(np.unique(x))<={0,1}
    y=np.asarray(mask,bool) if free else np.zeros_like(x,bool)
    low=(x==1)&(~y)
    high=(x==1)|y
    gain=(~high[:,0])&low[:,1]
    v={'gain':gain}
    div=2+m.shape[1]
    for name,a,t in [('M',slice(2,div),slice(div,None)),('C',slice(div,None),slice(2,div))]:
        v[name]=gain&low[:,a][:,0]&(~high[:,t].any(axis=1))
        v['best_'+name]=gain&low[:,a].any(axis=1)&(~high[:,t].any(axis=1))
        assert not (v[name]&~v['best_'+name]).any()
    v['neither']=gain&~high[:,2:].any(axis=1)
    v['both']=gain&low[:,2:div].any(axis=1)&low[:,div:].any(axis=1)
    groups=v['best_M']+0
    for k in ('best_C','neither','both'):groups=groups+v[k].astype(int)
    assert np.all(groups<=gain.astype(int))
    if not free:assert np.array_equal(groups,gain)
    return v


def columns(k,d,n):
    assert k in strength.LEVELS and d in (0,1) and n in CHOICES
    first=(14,d)
    extra=[(14,1-d)] if n==3 else [z for z in product(strength.SHARES,(0,1)) if z!=first] if n==9 else []
    assert len(extra)+2==n
    names=[k+'.B',f'{k}.O14.{d}']+[f'{k}.{arm}{r}.{u}' for arm in AXES for r,u in [first,*extra]]
    assert len(set(names))==len(names)==2*n
    return names


def masks(rows,coord,field,k,n,previous=False):
    assert n==2 or not previous
    loc={d:[coord[c] for c in columns(k,d,n)] for d in (0,1)}
    cols=np.asarray([loc[r['slot']] for r in rows])
    def collect(key):
        return np.take_along_axis(np.asarray([r[key] for r in rows],dtype=int),cols,axis=1)
    y=collect(field)
    uncertain=collect('cap')|collect('tie' if previous else 'any_tie')
    return {tag:compare(y[:,0],y[:,1],y[:,2:n+1],y[:,n+1:],uncertain,free)
            for tag,free in [('observed',False),('forced',True)]}


def switches(x,y):
    out={'double':x['gain']&y['gain']}
    for k,l in (('',''),('best_','best_')):
        out[l+'forward']=x[k+'C']&y[k+'M']
        out[l+'backward']=x[k+'M']&y[k+'C']
    return out


def counts(v):
    return dict(n=int(v.sum()),pairs=int(np.any(v.reshape(-1,8),axis=1).sum()))


def strict(cls,marks,view,field,rows,after,align):
    z=[]
    for a,b,pair,val in zip(rows,after,cls['labels'],marks['membership'],strict=True):
        idx=(list(range(4)) if view=='fixed' else list(range(4,8)))+list(range(8,12))
        used=idx+[i+12 for i in idx]
        y=[pair[0][j] for j in used]
        codes=[pair[1][j] for j in idx]
        bits=[];bad=False
        for h,(obj,tie) in enumerate([(a,'tie'),(b,'any_tie')]):
            for level in (('f1','n4') if view=='fixed' else ('n1','n4')):
                for arm in 'BMCO':
                    key=level+'.'+(arm if arm=='B' else arm+'14.'+str(obj['slot']))
                    col=align[key][h]
                    bits.append(int(obj[field][col]))
                    bad=bad or obj['cap'][col] or obj[tie][col]
        stable=(not bad and y[:8]==y[8:] and obs.encode(y)==bits and obs.encode(codes)==bits[8:]
                and bits[::4]==[0]*4 and bits[3::4]==[1]*4)
        numeric=stable and [val[j] for j in used]==[2-x for x in bits]
        z.append((stable,numeric))
    return np.asarray(z,bool).T


def paired(view,a,b,original,base,ident):
    point=switches(a,b)
    joint=switches(*original)
    out={k:counts(t) for k,t in point.items()}
    for k in ('double','forward','backward'):
        matched=point[k]&joint[k]
        out['matched_'+k]=counts(matched)
        out['two_'+k]=counts(matched&ident[0])
        out['two_amounts_'+k]=counts(matched&ident[1])
        assert not (point[k]&~base[k]).any()
    return out


def report(model):
    before=rates.read(rates.DATA/('rktrain'+model+'.json.gz'))
    after=strength.read(strength.DATA/('skytrain'+model+'.json.gz'))
    x=before['examples'];y=after['examples']
    align=layouts.aligned(before,after)
    earlier={k:v[0] for k,v in align.items()}
    later={k:i for i,k in enumerate(strength.columns())}
    assert all(later[k]==t[1] for k,t in align.items())
    cls=obs.open_file('outputs',model)
    marks=obs.open_file('totals',model)
    data=totals.study(model)
    parent=obs.report(model)
    result={}
    for field in ('score','exact'):
        earlier_flags={k:masks(x,earlier,field,k,2,True) for k in strength.LEVELS}
        runs={str(n):{k:masks(y,later,field,k,n) for k in strength.LEVELS} for n in CHOICES}
        trace={v:strict(cls,marks,v,field,x,y,align) for v in SCHEDULES}
        result[field]={}
        for n,f in runs.items():
            settings=result[field][n]={}
            for mode in ('observed','forced'):
                settings[mode]=o={'gains':{},'switches':{}}
                for k in strength.LEVELS:
                    vals=f[k][mode]
                    o['gains'][k]={key:counts(z) for key,z in vals.items()}
                    for key,z in vals.items():
                        assert not (z&~f[k]['observed'][key]).any()
                        if key in AXES:assert not (z&~runs['2'][k][mode][key]).any()
                for view,low in zip(SCHEDULES,('f1','n1'),strict=True):
                    ref=switches(runs['2'][low][mode],runs['2']['n4'][mode])
                    old=[earlier_flags[k][mode] for k in (low,'n4')]
                    t=o['switches'][view]=paired(view,f[low][mode],f['n4'][mode],old,ref,trace[view])
                    if n=='2':
                        for group in ('double','forward','backward'):
                            assert t['two_'+group].items()<=parent[field+'.'+view]['replay'][group].items()
                            if mode=='forced' and field=='score' and group!='double':
                                assert t['matched_'+group].items()<=data['switches'][view]['double_clear'][group].items()
            for view in SCHEDULES:
                for key,v in settings['forced']['switches'][view].items():
                    assert v['n']<=settings['observed']['switches'][view][key]['n']
    return result


def strict_examples(model):
    before=rates.read(rates.DATA/('rktrain'+model+'.json.gz'))
    after=strength.read(strength.DATA/('skytrain'+model+'.json.gz'))
    x=before['examples'];y=after['examples']
    align=layouts.aligned(before,after)
    earlier={k:v[0] for k,v in align.items()}
    later={k:i for i,k in enumerate(strength.columns())}
    cls=obs.open_file('outputs',model)
    marks=obs.open_file('totals',model)
    out={}
    for view,low in zip(SCHEDULES,('f1','n1'),strict=True):
        passed={}
        for field in ('score','exact'):
            base=switches(*(masks(x,earlier,field,k,2,True)['forced'] for k in (low,'n4')))
            claim=switches(*(masks(y,later,field,k,9)['forced'] for k in (low,'n4')))
            stable=strict(cls,marks,view,field,x,y,align)[1]
            for direction in ('forward','backward'):
                passed[field,direction]=set(np.flatnonzero(stable&base[direction]&claim[direction]).tolist())
        out[view]={}
        for direction in ('forward','backward'):
            shared=passed['score',direction]&passed['exact',direction]
            out[view][direction]=dict(amounts=len(passed['score',direction]),strings=len(passed['exact',direction]),
                joint=len(shared),pairs=len({j//8 for j in shared}),rows=sorted(shared),
                misroutes=sum(y[j]['slot']!=y[j]['annotated'] for j in shared),
                equal=sum(int(y[j]['same_total']) for j in shared))
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({m:dict(table=report(m),examples=strict_examples(m)) for m in '37'},indent=2))
