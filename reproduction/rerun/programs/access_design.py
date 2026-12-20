"""Construct every physical list and visible sublist from priority alone."""
from itertools import product
from mass_design import AXES
GRID=('Z','L','X','U','B','M','Y','C','O')
FAMILY=('M-B','Q-B','M-Q','H-M','E-H','V-X','V-B','W-V','J-V','J-I','U4-B','U6-B')
SECOND=('b-a','d-c','c-a','d-b','b-c','d-a','K-A','N-A','D-A','d-D','d-O','a-M')
OPTIONS=tuple(zip(GRID,AXES,strict=True))+(('Q',(144,216)),('H',(144,288)),('V',(36,288)),('W',(252,288)),('E',(288,288)))
SUPPORT=((144,144),(252,144),(144,36),(252,36))
WHICH=('grid','short','full')

def plan(weights):
    order=[sorted(range(384*j,384*j+384),key=lambda i:(-w[i%384],i)) for j,w in enumerate(weights)]
    def head(l,r):return sorted(order[0][:l]+order[1][:r])
    groups={k:dict(ids=[],formula=[],mapping=[{},{}],active=[] if k=='full' else None) for k in WHICH}
    def add(tag,k,first,ids,m,other,access=None):
        group=groups[tag]
        if ids not in group['ids']:group['ids'].append(ids)
        i=group['ids'].index(ids)
        spec=[i,m,other]
        j=next((z for z,u in enumerate(group['formula']) if u==spec and
                (access is None or group['active'][z]==access)),None)
        if j is None:
            j=len(group['formula'])
            group['formula'].append(spec)
            if access is not None:group['active'].append(access)
        assert k not in group['mapping'][first]
        group['mapping'][first][k]=j
    for first in (0,1):
        s=1-2*first
        for k,(n,m) in OPTIONS:
            add('grid',k,first,head(*(n,288-n)[::s]),*(m,288-m)[::s])
        for k,m in [('I',36),('J',288)]:add('short',k,first,head(*(36,0)[::s]),*(m,0)[::s])
        for j,(l,r) in enumerate(SUPPORT):
            cut=head(*(l,r)[::s])
            for mark,m in [('abcd',252),('AKND',144)]:
                add('full',mark[j],first,list(range(768)),*(m,288-m)[::s],access=cut)
    assert [len(groups[k]['ids']) for k in WHICH]==[5,2,1]
    assert [len(groups[k]['formula']) for k in WHICH]==[19,4,15]
    return groups
