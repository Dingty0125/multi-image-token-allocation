"""Finite common-mask ceilings. Action columns always refer to physical display slots."""
import numpy as np

BAL=('SS','SG','SR','GS','GG','GR','RS','RG','RR')
DIRECTED=('RG','SG','SR')
WIDE='SGR'
MENUS=DIRECTED+(WIDE,)


def columns(key):
    assert key in MENUS
    return tuple(i for i,t in enumerate(BAL) if set(t)<=set(key))


def envelope(values):
    """values has shape (pairs, two complementary questions, actions, fields).

    Fields are observed grade, low grade, high grade. Maximize separately on each field.
    These common and free scores are hindsight controls, not deployable policies.
    """
    assert values.ndim==4 and values.shape[1]==2 and values.shape[2]>0 and values.shape[3]==3
    assert np.all((values==0)|(values==1))
    common=values.sum(axis=1).max(axis=1)
    free=values.max(axis=2).sum(axis=1)
    conflict=free-common
    available=values.max(axis=2).min(axis=1)
    together=values.min(axis=1).max(axis=1)
    assert np.array_equal(conflict,available-together)
    assert np.logical_or(conflict==0,conflict==1).all()
    return free,common


def minus(a,b,low=None,high=None):
    """Independent outer grade bounds on the difference, including shared outcomes."""
    assert a.shape==b.shape and a.ndim==2 and a.shape[1]==3
    z=a-b[:,[0,2,1]]
    if low is not None:z[:,1]=np.maximum(z[:,1],low)
    if high is not None:z[:,2]=np.minimum(z[:,2],high)
    assert np.all((z[:,1]<=z[:,0])&(z[:,0]<=z[:,2]))
    return z


def choose(physical,slot):
    """Orient balanced policies after generation. The displayed action table stays unchanged."""
    assert physical.shape==(len(slot),len(BAL),3)
    assert np.all((slot==0)|(slot==1))
    return {t:np.where(slot[:,None],physical[:,BAL.index(t[::-1])],physical[:,BAL.index(t)]) for t in BAL}


def breakdown(a,b):
    x=a[:,0];y=b[:,0]
    return dict(win=int((x>y).sum()),loss=int((x<y).sum()),equal=int((x==y).sum()),
                positive=int(np.maximum(x-y,0).sum()),negative=int(np.maximum(y-x,0).sum()))


def shared(physical,slot):
    """Compute pair totals for the 19 balanced W comparisons per reader and width."""
    assert len(slot)%2==0 and (slot[::2]+slot[1::2]==1).all()
    assert np.all((physical[:,:,1]<=physical[:,:,0])&(physical[:,:,0]<=physical[:,:,2]))
    chosen=choose(physical,slot)
    P={k:v.reshape(-1,2,3).sum(axis=1) for k,v in chosen.items()}
    by_pair=physical.reshape(-1,2,len(BAL),3)
    F={};U={};contrasts={};report={}
    for key in MENUS:
        actions=columns(key)
        assert len(actions)==len(key)**2
        F[key],U[key]=envelope(by_pair[:,:,actions,:])
        contrasts[key+'.free-shared']=minus(F[key],U[key],0,1)
        report[key]=dict(shared=int(U[key][:,0].sum()),free=int(F[key][:,0].sum()),
                         attainable_both=int((F[key][:,0]==2).sum()),
                         common_both=int((U[key][:,0]==2).sum()),
                         common_neither=int((U[key][:,0]==0).sum()),
                         conflict_pairs=int((F[key][:,0]-U[key][:,0]).sum()))
    for key in DIRECTED:
        p,q=P[key],P[key[::-1]]
        assert np.all(p<=F[key]) and np.all(q<=F[key])
        assert np.all(p+q<=2*U[key]) and np.all(U[key]<=U[WIDE]) and np.all(F[key]<=F[WIDE])
        info=report[key]
        info.update(predicted=int(p[:,0].sum()),reversed=int(q[:,0].sum()),
                    recovered_pairs=int(((p[:,0]==2)&(U[key][:,0]<2)).sum()))
        for target in (key[0]*2,key[1]*2,key[::-1]):
            contrasts[key+'-'+target]=minus(p,P[target])
        for alt in (key,WIDE):
            contrasts[key+'-shared.'+alt]=minus(p,U[alt],-2,1)
            missing=F[alt]-p
            assert np.array_equal(p-U[alt],(F[alt]-U[alt])-missing)
            info['vs_'+alt]=dict(**breakdown(p,U[alt]),missed=int(missing[:,0].sum()),
                                 net=int((p[:,0]-U[alt][:,0]).sum()))
    assert len(contrasts)==19
    return contrasts,report


def optimum(common,conflicts,exceptions):
    """Maximum achievable total with up to b independently chosen pair exceptions."""
    assert all(type(v) is int and v>=0 for v in (common,conflicts,exceptions))
    return common+min(exceptions,conflicts)
