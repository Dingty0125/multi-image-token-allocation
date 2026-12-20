"""Compare three orientation policies on exactly the same eligible inputs."""
import argparse,json
from fractions import Fraction
from pathlib import Path
import numpy as np
from . import same_pages as p, panels, orientation as q

SEED=261275
PATHS={'ordinary':('ratio','one'),'split':('O','E')}
TERMS=('current_coin','current_other','other_coin')


def exchange(choice):
    """Each other question on the ordered pages receives a 1/(n-1) vote."""
    assert len(choice)>1 and set(choice)<={0,1}
    n=len(choice)
    slots=sum(map(int,choice))
    prob=[Fraction(slots-int(v),n-1) for v in choice]
    assert sum(prob)==slots
    return np.array([float(t) for t in prob])


def effects(boxes,bits):
    assert boxes.shape==(len(bits),3,17,3)
    levels={}
    columns={}
    for j,m in enumerate(p.a.MODELS):
        for v,name in enumerate(p.a.ROUTES):
            h=bits[:,v]
            b=exchange(h)
            weight=np.stack([h-.5,h-b,b-.5],axis=1)
            q.near(weight[:,0],weight[:,1]+weight[:,2])
            for path,tags in PATHS.items():
                items=[]
                for menu in tags:
                    targets=[p.a.COLUMNS.index(menu+d) for d in '01']
                    left,right=boxes[:,j,targets,:].transpose(1,0,2)
                    diff=left+q.linear(-1,right)
                    # Contrast coefficients act on x-y once, including all occurrences of the grade.
                    z=q.linear(weight,diff[:,None,:])
                    q.near(z[:,0,0],z[:,1,0]+z[:,2,0])
                    x,y=left[:,0],right[:,0]
                    current=np.where(h,x,y)
                    coin=(x+y)/2
                    control=np.array([np.mean([x[i] if t else y[i] for r,t in enumerate(h) if r!=i])
                                      for i in range(len(h))])
                    q.near(z[:,:,0],np.stack([current-coin,current-control,control-coin],axis=1))
                    items.append(z)
                    levels[m+'.'+menu+'.'+name]=np.stack([current,control,coin],axis=1).mean(0)
                assert tags[0]!=tags[1]
                items.append(items[1]+q.linear(-1,items[0]))
                for mode,vals in zip((*tags,path+'_delta'),items,strict=True):
                    for k,term in enumerate(TERMS):columns[m+'.'+mode+'.'+name+'.'+term]=vals[:,k].mean(0)
    return columns,levels


def calculate(source,field,literal,original=None):
    rows=source['rows']
    boxes=p.table(rows,field,literal)
    d=np.zeros(p.G)
    matrix=np.zeros((p.G,108,3))
    levels=np.zeros((p.G,24,3))
    names=methods=None
    units=0
    for i,gallery,weight,items in p.groups(rows,True):
        if len(items)==1:continue
        keys=np.array([[1-rows[ix[0]][t] for t in p.a.ROUTES] for ix in items])
        values=np.stack([boxes[ix].mean(0) for ix in items])
        z,r=effects(values,keys)
        if names is None:names,methods=list(z),list(r)
        assert list(z)==names and list(r)==methods
        matrix[i]+=weight*np.stack(list(z.values()))
        levels[i]+=weight*np.stack(list(r.values()))
        d[i]+=weight
        units+=len(items)
    assert units==813 and np.count_nonzero(d)==160
    assert len(names)==108 and len(methods)==24
    q.bracket(matrix)
    draws=np.random.default_rng(SEED).integers(p.G,size=(10000,p.G))
    freq=np.stack([np.bincount(z,minlength=p.G) for z in draws])
    den=freq@d
    assert den.min()>0
    dist=(freq@matrix[:,:,0])/den[:,None]
    q.near(dist[:,0::3],dist[:,1::3]+dist[:,2::3])
    q.near(dist[:,6::9],dist[:,3::9]-dist[:,0::9])
    q.near(dist[:,7::9],dist[:,4::9]-dist[:,1::9])
    q.near(dist[:,8::9],dist[:,5::9]-dist[:,2::9])
    mean=q.bracket(matrix.sum(0)/d.sum())
    res=panels.intervals(mean[:,0],dist,names)
    for name,(v,lo,hi) in zip(names,mean,strict=True):
        val=res['scores'][name]
        val.update(adverse=float(lo),favorable=float(hi))
    avg=levels.sum(0)/d.sum()
    for name,(current,control,coin) in zip(methods,avg,strict=True):
        terms=[res['scores'][name+'.'+t]['est'] for t in TERMS]
        q.near(terms,[current-coin,current-control,control-coin])
        if original is not None:
            prev=original['analysis']['scores'][name+'.other']
            here=res['scores'][name+'.current_other']
            for k in ('est','adverse','favorable'):q.near(prev[k],here[k])
    res.update(seed=SEED,eligible_mass=float(d.mean()),units=units,components=160,
               levels={k:dict(zip(('current','other','coin'),v.tolist(),strict=True))
                       for k,v in zip(methods,avg,strict=True)})
    return res


def report(root=p.a.DATA,reference=None):
    data=p.a.read(root)
    out={}
    for version in ('default','literal'):
        for field in ('score','exact'):
            k=version+'.'+field
            literal=version=='literal'
            parent=p.evaluate(data,field,literal) if reference is None else reference['panels'][k+'.distinct']
            out[k]=calculate(data,field,literal,parent)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=p.a.DATA)
    print(json.dumps(report(parser.parse_args().data),allow_nan=False,indent=2))
