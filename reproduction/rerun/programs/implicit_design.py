"""Masks for one unchanged, unlabeled ChartQA question applied to two same-grid charts."""
import re
from vtc.data import score
from bundle_design import tasks
from math import isfinite
PROMPT='Write one question that can be answered by reading this chart. Output only the question.'
def supported(q):
    return 'Question: '+q+'\nCan the question be answered from this chart? Reply Yes or No.'
def number(q):
    return 'Question: '+q+'\nWhich chart contains the information to answer the question? Reply with just the digit 1 or 2.'
def cues(q):
    stop='what which where how why when in on for does did during the is are were was do and or of to from if who at about by between a an based according what’s give find name identify calculate determine can have will would has among chart figure graph'.split()
    return {k.lower() for k in re.findall(r'\b(?:[A-Z][a-zA-Z]+|[0-9]+)\b',q) if k.lower() not in stop}
def grade(item,guess):
    return dict(correct=score(item.split,item.answer,guess),strict=int(item.answer.strip().casefold()==guess.strip().casefold()))
def layout(h,w):
    assert h%2==w%2==0
    n=h*w
    p=n//8
    assert 1<=p and n//2<n-p*2<n
    return dict(n=n,p=p,k=n-p*2)
def options(h,w,weights,divisions):
    a=layout(h,w)
    n,p,k=a['n'],a['p'],a['k']
    assert len(weights)==len(divisions)==2
    for r,t in zip(weights,divisions,strict=True):
        assert len(r)==n and all(isfinite(x) and x>=0 for x in r) and sorted(t)==list(range(n))
    order=[sorted(range(n),key=lambda x:(-r[x],x)) for r in weights]
    ids=[[v+i*n for v in r] for i,r in enumerate(order)]
    def both(m):
        return sorted(v for row in ids for v in row[:m//2])
    z=dict(vit=sorted(sorted(range(2*n),key=lambda x:(-weights[x//n][x%n],x))[:n]),
       balanced=both(n),split=both(k),
       div=sorted(x+i*n for i,row in enumerate(divisions) for x in row[:n//2]),
       grid=[v for v in range(2*n) if (v%w+v//w)%2==0])
    for i in (0,1):
        r=ids[i]
        z['whole'+str(i)]=sorted(r)
        z['pure'+str(i)]=sorted(r[:n//2])
        z['early'+str(i)]=sorted(r[:k])
        z['rest'+str(i)]=sorted(r[:n//2]+ids[1-i][:k-n//2])
        assert set(z['early'+str(i)])&set(z['rest'+str(i)])==set(z['pure'+str(i)])
    assert k%2==0
    return dict(preview=[sorted(r[:p]) for r in ids],options=z)
def pick(scores,flip):
    return int(scores[1-flip]>scores[flip])
def matched(scores):
    return int(scores[0][0]+scores[1][1]<scores[0][1]+scores[1][0])
def cases(cache,split,limit,offset):
    return [(key,hw,rows[0]) for key,hw,rows in tasks(cache,split,2,False,limit,offset)]
