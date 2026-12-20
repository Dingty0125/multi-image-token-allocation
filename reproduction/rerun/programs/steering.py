"""Score two order-specific interventions against the reader's own isolated answers.

The inputs are just six strings if comparing two interventions. Slot numbers
refer to display positions, never to the annotated evidence page.
"""
from itertools import product
from typing import NamedTuple

class Probe(NamedTuple):
    agreement: float
    changed: int
    anchors_distinct: int
    both_valid: int
    informative: int

def text(x):
    if not isinstance(x,str):raise TypeError('text answer required')
    return x.strip().casefold()
def present(x):return x not in (None,'','none')
def match(a,b):return int(present(a) and a==b)
def signed(anchors,interventions,normalize=text):
    """Positive for following the preferred slot, negative for following its rival."""
    z0,z1=map(normalize,anchors)
    u0,u1=map(normalize,interventions)
    own=match(u0,z0)+match(u1,z1)
    other=match(u0,z1)+match(u1,z0)
    valid=int(present(z0) and present(z1))
    result=Probe((own-other)/2,int(u0!=u1),int(z0!=z1),valid,valid*int(z0!=z1))
    assert abs(result.agreement)<=min(result.changed,result.anchors_distinct)
    return result
def test():
    test_vals=['','  A ','a','b','c','NONE']
    for x in product(test_vals,repeat=4):
        z=x[:2];u=x[2:];a=signed(z,u)
        assert a==signed(z[::-1],u[::-1])
        assert a.agreement==-signed(z[::-1],u).agreement
        assert a.agreement==-signed(z,u[::-1]).agreement
        if a.informative:
            assert signed(z,z).agreement==1 and signed(z,z[::-1]).agreement==-1
    assert signed(('Dog','cat'),('DOG','other')).agreement==.5
    assert signed(('0','1'),('1','0'),int).agreement==-1
    print('PASS 1296 string combinations and numeric zero')
if __name__=='__main__':test()
