"""Physical page masks. No page labels, answer keys or model responses are inputs."""
from spatial_priority import order
from preview_design import priority

WIDTHS=(768,192)
TAGS=('SS','GG','SG','GS','O','Paid')
OVERLAP={'768.SS':'B768','192.Paid':'B384','192.O':'S384'}
NAMES=tuple(f'{k}.{a}' for k in WIDTHS for a in TAGS)


def design(weights,slot):
    assert type(slot) is int and slot in (0,1)
    r=order(32,24)
    lists={'S':priority(weights),'G':[list(r),[i+768 for i in r]]}
    masks={}
    for k in WIDTHS:
        for a in TAGS:
            if a=='O':
                n=(7*k//8,k//8)[slot]
                counts=(n,k-n)
            elif a=='Paid':counts=((k+192)//2,)*2
            else:counts=(k//2,)*2
            selection='SS' if a in ('O','Paid') else a
            ids=sorted(i for h,t in enumerate(selection) for i in lists[t][h][:counts[h]])
            assert len(ids)==sum(counts) and ids==sorted(set(ids)) and 0<=ids[0]<=ids[-1]<1536
            assert sum(i<768 for i in ids)==counts[0]
            masks[f'{k}.{a}']=ids
    assert tuple(masks)==NAMES
    return masks
