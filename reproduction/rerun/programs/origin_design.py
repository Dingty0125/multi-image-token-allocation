"""Transport within-chart ranks, counts and nominal weights in local coordinates, without labels."""
from itertools import product
ORIGINS=(0,1)
SETTINGS=(0,1,'equal','average')
AXES=('display','ranking','count','weight')
def make(scores,n,display):
    """All inputs and output keys refer to display permutations of a fixed pair. No reference role."""
    assert len(scores)==2 and display in ORIGINS and n%2==0 and n>=4
    counts=[];rank=[];observed=[]
    for flip,w in enumerate(scores):
        assert len(w)==2*n and all(type(x)==int and x>=0 for x in w)
        keep=sorted(range(2*n),key=lambda i:(-w[i],i))[:n]
        d=sum(i<n for i in keep)
        r=max(1,min(d,n-1))
        observed.append(d)
        # In this display, the first slot was (flip xor display) in the donor.
        flip0=flip^display
        counts.append(n-r if flip0 else r)
        rank.append([sorted(range(n),key=lambda i:(-w[(a^flip0)*n+i],i)) for a in ORIGINS])
    choices=[];prefix=[];rules=[];outputs=[];plain=[]
    for j,k in product(ORIGINS,repeat=2):
        d=counts[k]
        ids=sorted(rank[j][0][:d])+sorted(n+i for i in rank[j][1][:n-d])
        assert ids==sorted(set(ids)) and len(ids)==n and sum(i<n for i in ids)==d
        if ids not in choices:choices.append(ids)
        row=choices.index(ids);prefix.append(row)
        for l,m in enumerate([*counts,n//2,sum(counts)/2]):
            setting=[row,m,n-m]
            if setting not in rules:rules.append(setting)
            idx=rules.index(setting)
            outputs.append(idx)
            if l==k:
                if row==len(plain):plain.append(idx)
                assert plain[row]==idx and d==m
    assert len(outputs)==16 and 1<=len(choices)==len(plain)<=4
    assert all(1<=m<n and 1<=v<n for _,m,v in rules)
    return dict(choices=choices,rows=prefix,rules=rules,outputs=outputs,plain=plain,aligned=counts,counts=observed)
def index(r,q,m):
    assert r in ORIGINS and q in ORIGINS and m in SETTINGS
    return (2*r+q)*4+SETTINGS.index(m)
