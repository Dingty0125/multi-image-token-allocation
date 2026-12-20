"""Two priorities assigned by display. The predicted slot is used only after both answers exist."""
from geometric_design import masks as spatial
from fraction_design import planner,schedule
from spatial_priority import order

PAIRS=('SS','SG','GS','GG')
WIDTHS=(96,384)
DIM=384
STANDALONE=('S0','S1','G0','G1')


def display(tag,slot):
    assert tag in PAIRS and slot in (0,1)
    return tag if slot==0 else tag[::-1]


def design(weights):
    assert len(weights)==2 and all(len(row)==DIM for row in weights)
    g=spatial('cord',False)
    assert g['grid']==[24,16,1]
    salient=planner(weights)[::3]
    ranks=[sorted(range(DIM),key=lambda i:(-w[i],i)) for w in weights]
    levels=[]
    for p,k in enumerate(WIDTHS):
        a=salient[p]
        b=g['levels'][p]
        f=schedule(DIM,k)
        assert a['k']==k==b['k'] and f==b['schedule']
        choices={}
        masks=[]
        for tag in PAIRS:
            ix=[]
            for n,x,y in zip(f['sizes'],a['ids'],b['ids'],strict=True):
                left=[i for i in (x if tag[0]=='S' else y) if i<DIM]
                right=[i for i in (x if tag[1]=='S' else y) if i>=DIM]
                assert len(left)==n and len(right)==k-n
                assert sorted(set(left+right))==left+right and len(left+right)==k
                ix.append(left+right)
            assert len(set(tuple(row) for row in ix))==3
            choices[tag]=ix
            masks.extend(ix)
        assert choices['SS']==a['ids'] and choices['GG']==b['ids']
        one={}
        for label in STANDALONE:
            side=int(label[1])
            if label[0]=='S':
                mask=sorted(DIM*side+i for i in ranks[side][:k])
            else:
                mask=sorted(DIM*side+i for i in order(*g['grid'])[:k])
            assert len(set(mask))==k and all(i//DIM==side for i in mask)
            if k==DIM and label[0]=='G':
                assert masks[one['S'+str(side)]]==mask
                one[label]=one['S'+str(side)]
            else:
                one[label]=len(masks)
                masks.append(mask)
        assert len(masks)==(16 if p==0 else 14)
        if p:
            for x,y in zip(levels[0]['images'][:12],masks[:12],strict=True):assert set(x)<set(y)
            for label in one:assert set(levels[0]['images'][levels[0]['sole'][label]])<set(masks[one[label]])
        levels.append(dict(k=k,images=masks,sole=one,schedule=f))
    return levels
