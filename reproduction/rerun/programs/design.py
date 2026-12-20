"""Local and remote design of reciprocal, equal-grid, equal-budget mask replays."""
from hashlib import sha256
from itertools import combinations
from collections import defaultdict
import re
import numpy as np
from vtc.data import grid_image,group_items

SEED=261216
ROUTES=('first','cover','context')
FIXED=('div','cover0')

def code(*xs):
    return sha256(('|'.join(map(str,(SEED,)+xs))).encode('utf8')).hexdigest()

def canonical(txt):
    return re.sub(r'\W+',' ',txt.casefold()).strip()

def design(cache,split):
    a,b=(group_items(cache,s,261215) for s in ('dev','test'))
    overlap={g[0].group for g in a}&{g[0].group for g in b}
    assert len(overlap)==1
    groups=a if split=='dev' else b
    strata=defaultdict(list)
    for items in groups:
        if len(items)<2 or items[0].group in overlap:continue
        pairs=[p for p in combinations(items,2) if canonical(p[0].question)!=canonical(p[1].question)]
        if not pairs: continue
        group=items[0].group
        q=min(pairs,key=lambda pair:code('pick',split,group,pair[0].row,pair[1].row))
        w,h=grid_image(items[0].image()).size
        strata[h//28,w//28].append(q)
    blocks=[]
    for hw,sets in sorted(strata.items()):
        sets.sort(key=lambda x:code('pair',split,x[0].group))
        for i in range(0,len(sets)-1,2):
            block=(sets[i],sets[i+1])
            name=code(split,block[0][0].group,block[1][0].group)
            blocks.append((name,hw,block))
    blocks.sort(key=lambda b:b[0])
    assert len({q.group for _,_,block in blocks for pair in block for q in pair})==2*len(blocks)
    return blocks

def baselines(hw,group,divisor):
    h,w=hw
    assert divisor in (4,8) and h%2==w%2==0
    n=h*w
    k=n//divisor
    rng=np.random.default_rng(int(code('random',group,divisor)[:16],16))
    uniform=sorted(map(int,rng.choice(n,k,replace=False)))
    # The upper-left phase of each cell. Thin in interleaved checkerboard order at 1/8.
    cells=[(i*w+j) for i in range(0,h,2) for j in range(0,w,2)]
    if divisor==8:
        cells=[v for v in cells if ((v//w)//2+(v%w)//2)%2==0][:k]
    assert len(cells)==k
    return {'random':uniform,'grid':cells}

def jobs(self_i,q,ms,extra=False):
    # Use complete 2x2 crossed assignments; keep sequence lengths and batch sizes constant.
    my,donor=ms[self_i],ms[1-self_i]
    todo=[('random',my['random']),('grid',my['grid'])]
    for m in FIXED:
        todo+=[(m+'.a',my[m]),(m+'.d',donor[m])]
    for m in ROUTES:
        todo+=[(m+'.a',my[m][q]),(m+'.h',my[m][1-q]),
               (m+'.d0',donor[m][0]),(m+'.d1',donor[m][1])]
    if extra:todo+=[('repeat',my['context'][q])]
    assert len({k for k,_ in todo})==len(todo)
    return todo
