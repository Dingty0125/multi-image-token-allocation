"""CORD groupings by annotated items; determined without reading model outputs."""
import re,random
from functools import lru_cache
from collections import defaultdict
from cord_design import eligible,code,amount,NAMES,R,H,W

def canonical(s):
    return re.sub('[^a-z]','',s.casefold())

def distinct(data):
    # A substring of any other receipt's annotated menu is ineligible.
    keys=defaultdict(set)
    for x in data:
        for item in x['items']:
            z=canonical(item)
            if len(z)>=6:keys[z].add(x['uid'])
    owner={}
    for z,v in keys.items():
        if len(v)!=1:continue
        uid=next(iter(v))
        if any(z in y and other!={uid} for y,other in keys.items()):continue
        owner[z]=uid
    out=[]
    for x in data:
        opts=[s for s in x['items'] if not re.search('[0-9]',s) and owner.get(canonical(s))==x['uid']]
        if not opts:continue
        chosen=min(opts,key=lambda s:(-len(canonical(s)),code('menu-tie',x['uid'],s)))
        out.append(dict(x,query=chosen))
    return out

def menus(meta,split,n,offset=0,limit=0):
    assert n in (2,4,8)
    rows=distinct(eligible(meta)[0][split])
    rows.sort(key=lambda x:code('menu-order',split,x['uid']))
    out=[]
    for i in range(0,len(rows)-n+1,n):
        block=rows[i:i+n]
        name=code('menu-block',split,n,*(x['uid'] for x in block))
        rng=random.Random(int(code('menu-map',name),16))
        order=rng.sample(range(n),n)
        assign=rng.sample(range(n),n)
        out.append((name,block,order,assign))
    return out[offset:offset+limit] if limit else out[offset:]

def question(item):
    return f'What is the total amount on the receipt that lists "{item}"? Answer with the amount only.'

READ_NAME='Read the name of one food or drink on this receipt. Output only the item name as printed.'
def which(item,n):
    return f'Which receipt lists "{item}"? Count images from 1 to {n} in the given order. Reply with the number only.'

def policy(n):
    assert n in (4,8)
    return dict(total=R,preview=R//(2*n),final=R//2,limit=R//4)

def menu_plans(vision,n):
    # Ranking within each page and global rank over the surviving pool.
    params=policy(n)
    f=params['final'];a=params['limit'];s=params['preview']
    assert len(vision)==n*R
    rows=[sorted(range(i*R,(i+1)*R),key=lambda v:(-vision[v],v)) for i in range(n)]
    pool=sorted((v for row in rows for v in row[:a]),key=lambda v:(-vision[v],v))
    desired=[sorted(row[:f]) for row in rows]
    pure=[sorted(row[:a]) for row in rows]
    preview=[sorted(row[:s]) for row in rows]
    late=[sorted(pure[i]+[v for v in pool if v//R!=i][:f-a]) for i in range(n)]
    for i in range(n):
        assert set(preview[i])<=set(pure[i])<=set(desired[i])
        assert set(late[i])&set(desired[i])==set(pure[i])
        assert len(late[i])==f and n*s+f==R
    return dict(early=desired,pure=pure,restricted=late,preview=preview,
                whole=[list(range(j*R,(j+1)*R)) for j in range(n)])

def uniform(n):
    from cord_design import thin_order
    return [sorted(v+i*R for v in thin_order()[:policy(n)['preview']]) for i in range(n)]

