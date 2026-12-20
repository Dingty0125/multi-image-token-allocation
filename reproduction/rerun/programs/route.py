"""Matched and reversed orientation scores. These functions take no ground-truth route."""
from math import isfinite
import re

def two_scores(first,second,negative=False):
    assert isfinite(first) and isfinite(second)
    return int(second<first if negative else second>first)

def from_clause(text,first,second):
    s=re.match(r'^Use the (photo|receipt) (with|without) ',text)
    assert s
    return two_scores(first,second,s[2]=='without')

def orientations(y0,y1,slot,base):
    assert slot in (0,1)
    assert all(isfinite(t) and 0<=t<=1 for t in (y0,y1,base))
    a,b=(y0,y1)[::1-2*slot]
    avg=(a+b)/2
    result=dict(chosen=a,other=b,gain=a-base,random=avg,shift=avg-base,value=(a-b)/2)
    assert abs(result['gain']-result['shift']-result['value'])<1.e-12
    return result
