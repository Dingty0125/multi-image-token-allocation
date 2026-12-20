"""Prospectively defined cached, uncached and reserve masks, plus ungraded timing inputs."""
from window_design import plans,rank,selector,ordered,project,cohort,digest

MENUS=('ratio','one')
ORIENTED=tuple(m+str(j) for m in MENUS for j in range(2))
CACHED=ORIENTED+('b768',)
DIRECT=tuple(t+k for t in ('s','r') for k in ORIENTED)
COLUMNS=CACHED+DIRECT
FILES=('place_design.py','session_design.py','session_core.py','session_pack.py','session_run.py')
PROFILE_HASH='593d41c4732528379af63e0b8616f1b98da0f2a0a2e0981f4c79cf3821de6864'


def ids_for(order,menu,slot,budget):
    assert len(order)==2 and menu in MENUS and slot in (0,1) and budget in (192,288,384)
    small=budget//8 if menu=='ratio' else 0
    amount=[budget-small,small]
    if slot:amount.reverse()
    ids=sorted(i for v,k in zip(order,amount,strict=True) for i in v[:k])
    assert len(ids)==len(set(ids))==budget
    assert [sum(i//768==j for i in ids) for j in range(2)]==amount
    return ids


def masks(weights):
    old=plans('window',4,False,weights)
    order=rank(weights,2)
    bank={k:old[k] for k in CACHED}
    for k in ORIENTED:assert ids_for(order,k[:-1],int(k[-1]),384)==old[k]
    for name in DIRECT:
        k=192 if name[0]=='r' else 288
        bank[name]=ids_for(order,name[1:-1],int(name[-1]),k)
    assert tuple(bank)==COLUMNS
    assert len({tuple(v) for v in bank.values()})==13
    return bank,selector(weights)


METHODS=('Shared','Balanced','Short','Cached','Wide','NewShort','Reserve')
STEPS=('vision','select1','pack1','read1','decode1','select2','pack2','read2','decode2')


def timed_order(i,menu,reverse,rep):
    assert 0<=i<21 and menu in MENUS and reverse in (0,1) and rep in (0,1)
    j=(i+3*reverse+5*MENUS.index(menu))%len(METHODS)
    seq=METHODS[j:]+METHODS[:j]
    return seq[::-1] if rep else seq


def profile_groups(rows):
    panels,control,_,_=cohort(rows)
    groups=[]
    for t in control:
        alt=ordered([project(r) for r in rows if r['pages']==t['pages'] and r['qsha']!=t['qsha']])
        if alt:groups.append(dict(pages=t['pages'][:2],items=[t,alt[0]]))
    assert len(groups)==21 and digest(groups)==PROFILE_HASH
    pages={k for g in groups for k in g['pages']}
    assert len(pages)==42==len({x['qsha'] for g in groups for x in g['items']})
    assert not pages.intersection(k for p in panels.values() for x in p for g in x['galleries'] for k in g['pages'])
    return groups

