"""Exact supplier probabilities for the crossed page and location comparisons."""
from itertools import product
from functools import lru_cache
import numpy as np
from .orientation import near

SIZES={'b384':(192,192),'ratio0':(336,48),'ratio1':(48,336)}
COLUMNS=tuple(SIZES)+tuple('r'+str(j)+'.'+k for j in range(4) for k in SIZES)
FAMILIES=('B','Own','E','S','00','10','01','11','Short')
ORDERS=('H','M1','M2','M')
MATCHINGS={'H':((0,1),(2,3)),'M1':((0,2),(1,3)),'M2':((0,3),(1,2))}
TERMS=('D_E','E.H-Own','E.M-Own','E.H-B','E.M-B','Own-B',
       'D_10','D_01','D_11','D_10-D_01','Page','Rank','Interaction','D_11-D_S','D_11-D_E',
       '10.H-Short','10.M-Short','11.H-Short','11.M-Short',
       '10.H-11.H','10.M-11.M','D_10-D_11','D_10-D_S','D_S')
# Preview type, number of question-level decisions and RI rankings per display.
MARKET={'B':('none',0,0),'Own':('none',0,4),'E':('none',0,2),'S':('large',2,0),
        '00':('large',4,4),'10':('large',2,4),'01':('large',4,2),'11':('large',2,2),'Short':('small',4,4)}
assert tuple(MARKET)==FAMILIES and len(set(TERMS))==24


def assign(policy,i,page_donor,rank_donor,long,short):
    """No annotation is an input. The recipient's own question is always at row i."""
    if policy=='B':return 'b384'
    if policy=='S':return 'ratio'+str(long[page_donor])
    if policy in ('E','Own'):
        return 'r'+str(rank_donor if policy=='E' else i)+'.b384'
    if policy=='Short':return 'r'+str(i)+'.ratio'+str(short[i])
    assert policy in ('00','10','01','11')
    slot=long[page_donor if policy[0]=='1' else i]
    rank=rank_donor if policy[1]=='1' else i
    return 'r'+str(rank)+'.ratio'+str(slot)


def direct(y,policy,label,long,short,independent=False):
    """Enumerate all fair first questions on both pairs. y is indexed by recipient and mask."""
    pairs=MATCHINGS[label]
    values=[]
    for flip in product((0,1),repeat=2):
        for other in product((0,1),repeat=2) if independent else (flip,):
            grades=[]
            for (pair,j,h) in zip(pairs,flip,other,strict=True):
                for i in pair:
                    arm=assign(policy,i,pair[j],pair[h],long,short)
                    grades.append(y[i,COLUMNS.index(arm)])
            values.append(sum(grades)/4)
    assert len(values)==(16 if independent else 4)
    return sum(values)/len(values)


def paired_weights(policy,long,short):
    rows={}
    for label,edges in MATCHINGS.items():
        a=np.zeros((4,len(COLUMNS)))
        for pair in edges:
            for i in pair:
                for d in pair:a[i,COLUMNS.index(assign(policy,i,d,d,long,short))]+=.5
        assert np.array_equal(a.sum(axis=1),np.ones(4))
        rows[label]=a/4
    rows['M']=(rows['M1']+rows['M2'])/2
    if policy in ('B','00','Own','Short'):
        assert all(np.array_equal(t,rows['H']) for t in rows.values())
    return rows


def differences(z):
    """Operate on grades or the coefficients themselves, preserving cancellations."""
    y={k:v['H']-v['M'] for k,v in z.items()}
    a,b,c=y['10'],y['01'],y['11']
    page=(a+c-b)/2
    rank=(b+c-a)/2
    near(page+rank,c)
    near(page-rank,a-b)
    result=[y['E'],*[z['E'][s]-z[k]['H'] for k in ('Own','B') for s in ('H','M')],
            z['Own']['H']-z['B']['H'],a,b,c,a-b,page,rank,c-a-b,c-y['S'],c-y['E'],
            *[z[k][s]-z['Short']['H'] for k in ('10','11') for s in ('H','M')],
            *[z['10'][s]-z['11'][s] for s in ('H','M')],a-c,a-y['S'],y['S']]
    return dict(zip(TERMS,result,strict=True))


@lru_cache(maxsize=256)
def policy_bank(long,short):
    assert len(long)==len(short)==4 and all(type(h) is int and h in (0,1) for h in long+short)
    arm={k:paired_weights(k,long,short) for k in FAMILIES}
    delta=np.stack(list(differences(arm).values()))
    assert np.array_equal(delta.sum(axis=(1,2)),np.zeros(len(TERMS)))
    for z in arm.values():
        for v in z.values():v.flags.writeable=False
    delta.flags.writeable=False
    return arm,delta


def alias_groups(masks):
    """One latent grade per physically identical mask for the same recipient."""
    rows={}
    for j,k in enumerate(COLUMNS):rows.setdefault(masks[k],[]).append(j)
    return [v for v in rows.values() if len(v)>1]


def reduce_same(coefficients,values,classes):
    a=coefficients.copy()
    for keys in classes:
        assert len(keys)>1
        for j in keys[1:]:
            assert np.array_equal(values[:,keys[0]],values[:,j])
            a[:,:,keys[0]]+=a[:,:,j]
            a[:,:,j]=0
    return a


def bound(coef,boxes,classes):
    """Net identical calls before substituting low and high grades."""
    assert coef.shape==(24,4,15) and boxes.shape==(4,15,5)
    a=reduce_same(coef,boxes,classes)
    pos=np.maximum(a,0.)
    neg=np.minimum(a,0.)
    out=np.einsum('tij,ijb->tb',pos,boxes)+np.einsum('tij,ijb->tb',neg,boxes[:,:,[0,2,1,4,3]])
    near(out[:,0],np.einsum('tij,ij->t',coef,boxes[:,:,0]))
    assert np.all(np.diff(out[:,[3,1,0,2,4]],axis=1)>=-1e-12)
    return out


def ledger(arm,sel,reader,lengths):
    assert all(len(row)==4 for row in (sel,reader)) and lengths.shape==(4,15)
    assert min(sel)>0 and min(reader)>0 and 0<lengths.min()<=lengths.max()<=32
    prices={}
    for k,(kind,num,ranks) in MARKET.items():
        extra={'none':0,'large':384,'small':192}[kind]*num
        total=4*384+extra
        assert total==(1536 if k in ('B','Own','E') else 3072 if k in ('00','01') else 2304)
        row=dict(reads=4,decisions=num,selector_rows=2*num,rankings=ranks,reader_sites=1536,
                 preview_sites=extra,visual=total,selector_text=sum(sel)*num/4,reader_text=sum(reader))
        for label,v in arm[k].items():row['generated.'+label]=float(np.sum(4*v*lengths))
        prices[k]=row
    return prices
