"""Derive anonymous connected units from the same question identities used for page scoring."""
from pathlib import Path
import argparse
from . import page_bank as raw
from .score import read,item
from analysis.session_links import connected


def units(work):
    spec,_,rows,_=raw.setup(work,'bkeval3')
    assert len(rows)==292 and raw.d.digest(rows)==spec['order']
    ids=sorted(t['key'] for t in rows if t['panel']=='double')
    assert len(set(ids))==len(ids)==173
    groups=[set() for _ in rows]
    by_panel={'window':set(),'double':set()}
    for i,r in enumerate(rows):
        record=read(item(work,'bkeval3',i))
        assert record['key']==r['key']
        p=r['panel']
        slot=r['doc'] if p=='window' else 119+ids.index(r['key'])
        assert not groups[slot]
        for g,h in zip(r['galleries'],record['galleries'],strict=True):
            raw.sel.requests(g,h)
            terms={q['qsha'] for q in g['items']}
            groups[slot].update(terms)
            by_panel[p].update(terms)
    assert all(groups) and all(len(x)==4 for x in groups[:119])
    assert len(by_panel['window']&by_panel['double'])==18
    return connected(groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    z=units(p.parse_args().work)
    assert z==read(raw.bi.DATA/'arrival/bank-links.json')
    print(len(z),'connected groups verified')
