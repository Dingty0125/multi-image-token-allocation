"""Exact orientation coefficients on one four-question, two-source display."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from .orientation import near

B=2
LABELS=(0,1,B)
PAIRINGS=((1,0,3,2),(2,3,0,1),(3,2,1,0))
TERMS=('residual','D11','D10','D01','S','W','S-W','I','D_M','D_C','HM-ShortM','GM-ShortM')
RULES=('B','00','10','01','11','M','C','oppose','coin_p','coin_w','ShortM','ShortC','ShortO')
SEED=261330


def cell(p,w):
    """Slot 0 favored has index 2 on either axis, equal index 1 and slot 1 favored index 0."""
    def axis(x):
        assert x in LABELS
        return (2,0,1)[x]
    return axis(p)*3+axis(w)


def actions(x,y,z):
    """Supplier, recipient and recipient short choices. Does not take any grades."""
    assert {x,y,z}<={0,1}
    return {
        'B':((B,B),),'00':((y,y),),'10':((x,y),),'01':((y,x),),'11':((x,x),),
        'M':((B,x),),'C':((x,B),),'oppose':((x,1-x),),
        'coin_p':((x,0),(x,1)),'coin_w':((0,x),(1,x)),
        'ShortM':((B,z),),'ShortC':((z,B),),'ShortO':((z,z),)}


def law(pairing):
    assert len(pairing)==4
    v=np.zeros((4,4))
    for i,j in enumerate(pairing):
        assert pairing[j]==i and i!=j
        v[i,j]=.25
    return v


def check_law(table):
    assert table.shape==(4,4) and np.isfinite(table).all() and table.min()>=0
    assert not np.any(np.diag(table))
    for k in (0,1):near(table.sum(k),.25)


def weights(table,long,short):
    """Expected average over both answers. Rows of table identify the first request."""
    check_law(table)
    assert len(long)==len(short)==4
    out={k:np.zeros((4,9)) for k in RULES}
    for i,j in permutations(range(4),2):
        for r in (i,j):
            menu=actions(long[i],long[r],short[r])
            assert tuple(menu)==RULES
            for name,pairs in menu.items():
                for p,w in pairs:out[name][r,cell(p,w)]+=.5*table[i,j]/len(pairs)
    for z in out.values():near(z.sum(1),.25)
    return out


def difference(a,b):
    return {k:a[k]-b[k] for k in RULES}


def factor(a,b,long):
    """Includes first/second averaging and the recipient mass of one fourth."""
    check_law(a)
    check_law(b)
    return ((np.array(long)==0).astype(float)@(a-b))/2


def analytic(coeff):
    basis=np.zeros((3,9))
    for u,(x,y) in enumerate([((0,0),(1,1)),((0,1),(1,0)),((B,0),(B,1))]):
        basis[u,cell(*x)]=1.
        basis[u,cell(*y)]=-1.
    return np.einsum('i,uj->uij',coeff,basis)


@lru_cache(None)
def design(long,short,order='G'):
    h,g1,g2=map(law,PAIRINGS)
    g={'G':(g1+g2)/2,'G1':g1,'G2':g2}[order]
    A,Z=[weights(m,long,short) for m in (h,g)]
    d=difference(A,Z)
    for k in ('B','00','ShortM','ShortC','ShortO'):near(d[k],0)
    f=factor(h,g,long)
    near(f.sum(),0)
    joint,opposite,steer=analytic(f)
    near(d['11'],joint)
    near(d['10']-d['01'],opposite)
    near(d['oppose'],opposite)
    near(d['M'],steer)
    sites=(d['10']+d['11']-d['01'])/2
    mass=(d['01']+d['11']-d['10'])/2
    near(sites,d['coin_p'])
    near(mass,d['coin_w'])
    near(sites+mass,d['11'])
    linear=np.stack([d['11'],d['10'],d['01'],sites,mass,sites-mass,
                     d['11']-d['10']-d['01'],d['M'],d['C'],A['M']-A['ShortM'],Z['M']-Z['ShortM']])
    assert linear.shape==(len(TERMS)-1,4,9)
    near(linear.sum(2),0)
    for m in [*A.values(),*Z.values(),f,linear]:m.flags.writeable=False
    return A,Z,f,linear


def linear_box(coeff,values):
    """Grade axis last. One coefficient per physical execution, merged before perturbations."""
    assert values.shape[:2]==coeff.shape[-2:]==(4,9)
    assert values.shape[-1]==5 and len(values.shape)==4
    def dot(w,x):
        return np.einsum('sij,ijm->sm',w,x)
    pos=coeff.clip(min=0)
    neg=coeff.clip(max=0)
    result=[dot(coeff,values[...,0])]
    for k in (1,3):
        lo=values[...,k]
        hi=values[...,k+1]
        result+=[dot(pos,lo)+dot(neg,hi),dot(pos,hi)+dot(neg,lo)]
    return np.stack(result,axis=-1)


def residual(x,sign):
    """One row, one sign. Return point joint less best fixed-site gap, and both adverse ranges."""
    assert x.shape[0]==9 and x.shape[-1]==5 and x.ndim==3 and sign in (-1,1)
    hi,lo=(8,0) if sign==1 else (0,8)
    gap=x[hi,:,0]-x[lo,:,0]
    width=np.ptp(x[:,:,0].reshape(3,3,-1),axis=1).max(0)
    out=[gap-width]
    for k in (1,3):
        low=x[:,:,k].copy()
        high=x[:,:,k+1].copy()
        assert np.all(low<=x[:,:,0]) and np.all(x[:,:,0]<=high)
        # Joint minus a range is nondecreasing in the high diagonal, nonincreasing in the low one.
        # For the minimum, fix those two endpoints, then maximize a single row's attainable range.
        a,b=low.copy(),high.copy()
        b[hi]=a[hi]
        a[lo]=b[lo]
        diffs=[]
        for row in range(3):
            for i,j in permutations(range(3),2):diffs.append(b[3*row+i]-a[3*row+j])
        largest=np.maximum(np.max(diffs,axis=0),0)
        out.append(a[hi]-b[lo]-largest)
        # To minimize the maximum row range, choose freely and independently inside each interval.
        low[hi]=high[hi]
        high[lo]=low[lo]
        smallest=(low.reshape(3,3,-1).max(1)-high.reshape(3,3,-1).min(1)).max(0).clip(min=0)
        out.append(high[hi]-low[lo]-smallest)
    return np.stack(out,axis=-1),width


def evaluate(long,short,values,mode='G'):
    """Input has axes recipient, physical grid action, metric and [point,first bounds,any bounds]."""
    assert np.isfinite(values).all() and values.min()>=0 and values.max()<=1
    A,Z,f,T=design(tuple(long),tuple(short),mode)
    linear=linear_box(T,values)
    bound=np.zeros_like(linear[0])
    ceiling=np.zeros_like(bound[:,0])
    for j,c in enumerate(f):
        if c==0:continue
        box,width=residual(values[j],np.sign(c))
        bound+=abs(c)*box
        ceiling+=abs(c)*width
    near(linear[0,:,0]-ceiling,bound[:,0])
    out=np.concatenate((bound[None],linear),0)
    assert out.shape==(len(TERMS),values.shape[2],5)
    for k in (1,3):
        assert np.all(out[...,k]<=out[...,0]+1.e-12) and np.all(out[...,0]<=out[...,k+1]+1.e-12)
    assert np.all(out[...,3]<=out[...,1]+1.e-12) and np.all(out[...,2]<=out[...,4]+1.e-12)
    levels={name:{q:np.einsum('ij,ijm->m',matrix,values[...,0])
                  for q,matrix in columns.items()} for name,columns in [('H',A),(mode,Z)]}
    return out,dict(U_W=ceiling,**{k+'.'+q:v for k,g in levels.items() for q,v in g.items()})
