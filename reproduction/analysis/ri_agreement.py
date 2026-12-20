"""Compare only the five predeclared original-wording policy pairs with native support in both paths."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from . import ri as r,matched_gaps as h

PAIRS=(('RR','SS'),('RR','GG'),('SG','RR'),('RO','RR'),('RO','SO'))
NAMES=('RR','SS','GG','SG','RO','SO')


def column(k,name,s):
    """Independent reconstruction from the two physical display slots."""
    assert k in (96,384) and s in (0,1) and name in NAMES
    physical=name+'%d'%s if name in ('RO','SO') else name if s==0 else name[::-1]
    direct=r.COLS.index(f'A.{k}.{physical}')
    native='n1' if k==96 else 'n4'
    action='O'+str(s) if name.endswith('O') else 'B'
    if name[0]=='R':
        j=r.COLS.index(native+'.'+action)
        assert direct!=j
        return direct,j,None,r.LINKS.index('native.'+str(k)+'.'+physical),None
    ranking='SS' if name=='SO' else physical
    key=ranking+'.'+action
    j=r.mx.COLS.index(native+'.'+key)
    mid=r.mx.COLS.index(str(k)+'.'+key)
    return direct,j,mid,r.LINKS.index('repeat.'+str(k)+'.'+physical),str(k)+'.'+key


def verify(z,hist,k,name,f,left,right):
    assert len(left)==len(right)==len(z['examples'])==len(hist['examples'])
    cols=[column(k,name,i) for i in (0,1)]
    jac=0
    for i,(a,b) in enumerate(zip(z['examples'],hist['examples'],strict=True)):
        j,t,mid,link,ref=cols[a['slot']]
        x=a[f][j]
        y=(a if mid is None else b)[f][t]
        assert x==left[i] and y==right[i]
        change=a['changes'][f][link]
        if mid is not None:
            assert change==int(x!=b[f][mid])
            delta=int(y!=b[f][mid])
            if f!='tie':assert delta==b['changes'][f][hist['links'].index('direct.'+ref)]
            assert (change^delta)==int(x!=y)
        else:assert change==int(x!=y)
        jac+=int(x!=y)
    return jac


def reader(z,hist,dev=False):
    r.validate(z,dev)
    r.mx.validate(hist,dev)
    assert z['name'][-1]==hist['name'][-1]
    assert all(all(a[f]==b[f] for f in r.IDS) for a,b in zip(z['examples'],hist['examples'],strict=True))
    m=z['name'][-1]
    slot=np.asarray([a['slot'] for a in z['examples']])
    old=r.mx.select(hist)
    out={}
    for grade in h.GRADES:
        full=None if dev else r.tables(z,hist,grade)[0]['ordinary']
        rows=out[grade]={}
        for k in r.WIDTHS:
            step=h.W[k]
            both={}
            mismatches={}
            for f in (grade,'cap','tie'):
                values=r.triples(z,f) if f==grade else np.tile(
                    np.asarray([v[f] for v in z['examples']],dtype=np.int32)[:,:,None],(1,1,3))
                _,ordinary=r.readouts(values,slot,'A',k)
                split=r.split_arms(values,slot,step)
                for t in NAMES:
                    x=ordinary[t][:,0]
                    a='O' if t.endswith('O') else 'B'
                    if t[0]=='R':y=split[a][:,0]
                    else:y=old[step,'SS' if t=='SO' else t,a][f]
                    mismatches[t,f]=verify(z,hist,k,t,f,x,y)
                    both[t,f]=x,y
            for l,v in PAIRS:
                order=[(q,i) for i in range(2) for q in (l,v)]
                scores=[both[q,grade][i] for q,i in order]
                flags=[both[q,'cap'][i]|both[q,'tie'][i] for q,i in order]
                name=f'{m}.{k}.{l}-{v}'
                row=h.compare(*scores,flags=flags)
                assert row['changed_left']==mismatches[l,grade]
                assert row['changed_right']==mismatches[v,grade]
                assert row['n']==(8 if dev else 1488)
                if full is not None:
                    assert [row['direct_net'],*row['direct_flags']]==full[name].sum(0).tolist()
                rows[name]=row
        assert len(rows)==10
    return out


def evaluate(root=None):
    assert __debug__
    folder=r.DATA.parent if root is None else Path(root)
    z=[r.read(folder/'ri'/(v+'.json.gz')) for v in r.KEYS]
    parts=[]
    for current in z:
        hist=r.reconcile(current,folder)
        assert sum(v['slot']!=v['annotated'] for v in current['examples'])==16
        parts.append(reader(current,hist))
    for a,b in zip(*(obj['examples'] for obj in z),strict=True):assert all(a[i]==b[i] for i in r.IDS)
    return {g:parts[0][g]|parts[1][g] for g in h.GRADES}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    print(json.dumps(evaluate(p.parse_args().data),allow_nan=False))
