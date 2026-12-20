"""Frozen joint order and binary assignments. No proposal or optimization uses the new answers."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from . import channel_policy as p,arrival_stats as base
from . import order_small,mix_common,mix_inputs

EXPECTED={'matched-workloads':'295e519479ac990b8f4ef9971734f65a6ca531fd872be7273ea6a6bfb86f3975',
          'order-short':'d91b64a158b551ecde1eb405cebff66de15f605773e72945c62758246efd6a7c'}
KEYS=('11','B','M','C','ShortO','ShortM','ShortC','oppose','coin_p','coin_w','10','01')


def assignments(root,views):
    t={}
    for k,h in EXPECTED.items():
        raw=(root/(k+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==h
        t[k]=json.loads(raw)
    orders=t['order-short']['2']['lists']
    flags=t['matched-workloads']['short']['binary']
    profiles,_=mix_inputs.profiles(views)
    x,y=[[int(k) for k in flags[s]] for s in ('x','y')]
    assert mix_common.balance(profiles,x,y)['identical']
    assert len(orders)==len(x)==len(y)==119
    h,u,v=map(p.law,p.PAIRINGS)
    g=(u+v)/2
    signed=[]
    for a,b,q,tag in zip(x,y,orders,profiles,strict=True):
        assert len(q['X'])==8 and q['Y']==[[j,i] for i,j in q['X']]
        sides=[]
        for s in ('X','Y'):
            counts=Counter(map(tuple,q[s]))
            matrix=[[counts[i,j] for j in range(4)] for i in range(4)]
            types=[(i//2,tag[i*2:i*2+2],tag[i*2+8:i*2+10]) for i in range(4)]
            assert order_small.works(matrix,types)
            table=np.asarray(matrix)/8.
            p.check_law(table)
            sides.append(table)
        assert np.array_equal(sides[0].T,sides[1])
        signed.append({'eight':sides,'binary':[h if r else g for r in (a,b)]})
    return signed


def summarize(table,long,short,values):
    """Contrasts to own split Short for each channel, merging terms before freeing grades."""
    a,b=[p.weights(r,long,short) for r in table]
    rows={}
    for name in KEYS:
        left,right=a[name],b[name]
        anchor={'C':'ShortC','M':'ShortM'}.get(name,'ShortO')
        ref=a[anchor]
        p.near(ref,b[anchor])
        coeff=np.stack([left,right,ref,left-right,left-ref,ref-right])
        rows[name]=p.linear_box(coeff,values)
    return rows


def reduce(records):
    out={}
    fields=('X','Y','Short','X-Y','X-Short','Short-Y')
    for setting in ('eight','binary'):
        out[setting]={}
        for name in KEYS:
            values=np.mean([r[setting][name] for r in records],axis=0)
            assert values.shape==(6,4,5)
            p.near(values[0,:,0]-values[1,:,0],values[3,:,0])
            p.near(values[4,:,0]+values[5,:,0],values[3,:,0])
            out[setting][name]={g:{k:base.ci.bounds(t) for k,t in zip(fields,values[:,j],strict=True)}
                                      for j,g in enumerate(base.METRICS)}
    return out
