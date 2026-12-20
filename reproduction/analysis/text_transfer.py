"""One fixed secondary family on the same 119 question groups and nine new read tables."""
from math import fsum
import numpy as np

from . import text_effect as e, location_policy as pos
from . import location_inputs, bank_inputs, session_inputs
from .arrival_inputs import chosen
from .orientation import near


def inputs(root, base):
    v, loc, _ = location_inputs.read(root)
    c, _, joint, _ = session_inputs.read(root)
    bank, displays, previous, _ = bank_inputs.read(root)
    assert v == c == displays['window']
    assert joint == previous
    for u, g in zip(v,base,strict=True):
        assert all(u[k] == g[k] for k in u if k != 'questions')
        for q,r in zip(u['questions'],g['questions'],strict=True):
            assert q == {k:r[k] for k in q}
    return loc,joint,bank['rows']['window']


def instance(cell, views, loc, joint, bank, j):
    """Return physical ID, grade/diagnostics, page ID. A balanced quota uses ID 2."""
    qs = views[j]['questions']
    long = [q['large'] for q in qs]
    small = [q['small'] for q in qs]
    if cell == 'bank':
        rows = bank[j]
        def action(i,b):
            slot = chosen(rows[b]['scores'],2)
            key = ('first','second')[slot]
            val, = rows[i]['calls'][key]
            return key,val,slot
        text = sum(r['text'] for r in rows)
    else:
        model, tag = cell.split('.')
        if model == 'joint':
            rows = joint[j]
            def action(i,b):
                key = tag+str(long[b])
                return key,rows[i]['calls'][key],long[b]
        else:
            masks = loc[model][j]['masks']
            rows = loc[model][j]['records']
            def action(i,b):
                arm = pos.assign(tag,i,b,b,long,small)
                return masks[arm],rows[i]['calls'][arm],2 if tag=='E' else long[b]
        text = sum(r['reader_text'] for r in rows)
    return action,text,sum(q['selector_text'] for q in qs)/2


def realization(cell, views, tables, start, plan):
    """Four supplier columns collapse to fewer masks or pages when physical inputs coincide."""
    edges = e.edges(plan)
    den = 2*plan['denominator']
    grades = np.zeros((4,2,4,4,5))
    lengths = np.zeros((2,4,4))
    y = np.zeros((4,2,4,4))
    coeff = {k:np.zeros((2,4,4),dtype=np.int64) for k in edges}
    slots = {k:np.zeros((2,4,3),dtype=np.int64) for k in edges}
    prompt = selector = 0.
    for d in (0,1):
        fetch,t,s = instance(cell, views, *tables, start+d)
        prompt += t/2
        selector += s/2
        for i in range(4):
            calls = {}
            for b in range(4):
                key, val, slot = fetch(i,b)
                idx,x,q = calls.setdefault(key,(len(calls),val,slot))
                assert x == val and q == slot
                z = grades[:,d,i,idx] = e.stats.boxes([val])
                lengths[d,i,idx] = val[2]
                y[:,d,i,b] = z[:,0]
                for k,mat in edges.items():
                    coeff[k][d,i,idx] += mat[i,b]
                    slots[k][d,i,slot] += mat[i,b]
    for k in edges:
        assert np.all(slots[k].sum(1) == slots['Near'].sum(1))
        assert np.all(coeff[k].sum(-1) == den)
    prob = {k:a/den for k,a in coeff.items()}
    page = {k:a/den for k,a in slots.items()}
    levels,bands = e.evaluate(grades,prob,plan,y)
    diag = {}
    for label in e.CONTRAST:
        mask_tv, changed = e.total_variation(prob,label)
        slot_tv, shifted = e.total_variation(page,label)
        assert slot_tv <= mask_tv+1.e-12 and shifted <= changed+1.e-12
        if cell.endswith('.E'):
            assert slot_tv == shifted == 0
        if cell.endswith('.10') or cell == 'bank' or cell.startswith('joint.'):
            near(mask_tv,slot_tv)
        for term,value in zip(('mask_tv','changed_mask','page_tv','changed_page'),
                              (mask_tv,changed,slot_tv,shifted),strict=True):
            diag[cell+'.'+label+'.'+term] = value
    return (levels, bands, prices(cell,prob,prompt,selector,lengths)), diag


def prices(cell,prob,prompt,selector,lengths):
    """Charges per four requests on one display. Both orders are averaged."""
    quota_only = cell.endswith('.E')
    joint = cell.startswith('joint.')
    bank = cell == 'bank'
    if bank:
        # Two 16-token headers per pair. Both the scoring and answer suffixes fork these.
        prompt = prompt-4*18+4*16
        selector -= 4*16
    elif joint:
        prompt -= 2*18
    elif quota_only:
        selector = 0.
    ranks = 0 if bank or joint else (4 if cell.endswith('.10') else 2)
    scorer = 0 if bank or quota_only else 2*384
    reader = 2*384 if joint else 4*384
    total = scorer+reader
    assert total == (1536 if quota_only or bank or joint else 2304)
    return {k:dict(reader_text=prompt,selector_text=selector,selector_calls=0 if quota_only else 2,
                   selector_rows=0 if quota_only else 4,ranking_calls=ranks,
                   reader_visual=reader,selector_visual=scorer,setup_visual=0,visual=total,
                   generated=float((p*lengths).sum()/2)) for k,p in prob.items()}


def cases(views,tables,frozen):
    for u,plan in enumerate(frozen['blocks']):
        diag = {k+'.'+j:t for k,v in e.matching(plan).items() for j,t in v.items()}
        diag.update(varied=int(plan['varied']),four_input=1,in_block=1.)
        meta = dict(group=u,galleries=[2*u,2*u+1],mass=1.,n=4)
        row = dict(meta=meta,assignment=diag,outcomes={})
        for cell in e.MODELS:
            out, fields = realization(cell, views, tables, 2*u, plan)
            diag.update(fields)
            row['outcomes'][cell] = out
        yield row


def build(root):
    frozen,views,w,design = e.join('window',root)
    tables = inputs(root,views)
    rows = list(cases(views,tables,frozen))
    assert len(rows) == 119 and np.all(w == 1.)
    samples = np.random.Generator(np.random.PCG64(e.SEED)).integers(119,size=(10000,119))
    counts = np.stack([np.bincount(x,minlength=119) for x in samples])
    result = e.aggregate('transfer',rows,w,counts,e.MODELS,e.SEED)
    result.update(lock={k:v for k,v in frozen.items() if k != 'blocks'},design=design)
    return result
