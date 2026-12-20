"""Masks, request panels, immutable job dependencies and timing pairs for isolated readers."""
from session_design import profile_groups
from window_design import digest,distinct_requests,schedule,rank,plans
from place_design import population

FILES=('session_time.py','bank_design.py','bank_core.py','bank_time.py','bank_run.py')
ACTIONS=('first','second','wide')


def parts(rows,dev):
    cases=[dict(panel='window',doc=i,**g) for i,g in enumerate(population(rows,dev))]
    if not dev:
        groups=schedule(rows,'double',False)[0]
        cases += [dict(panel='double',doc=i,**g) for i,g in enumerate(groups)]
    n=sum(len(set(distinct_requests(g))) for p in cases for g in p['galleries'])
    assert n==(8 if dev else 1783) and len(cases)==(1 if dev else 292)
    timing=profile_groups(rows)[:1 if dev else 21]
    return cases,timing


def paths(dev):
    return ('cssm3',) if dev else ('cseval3','bpeval3','aodeval3')


def select(weights):
    scores=rank(weights,2)
    ids=[sorted(v[:384]) for v in scores]
    wide=plans('window',4,False,weights)['b768']
    assert sum(ids,[])==wide
    local=[[x-768*j for x in v] for j,v in enumerate(ids)]
    for w,a in zip(weights,local,strict=True):
        assert sorted(sorted(range(768),key=lambda i:-w[i])[:384])==a
    return ids,local,wide


def agenda(i):
    assert 0<=i<21
    return [(rev,r,j) for rev in range(2) for r in range(2)
            for j in (('A','W') if (i+rev+r)%2==0 else ('W','A'))]
