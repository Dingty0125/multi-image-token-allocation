"""Project MP and external inputs to image order and the supplied question only."""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
from window_design import project,ordered,distinct_requests,identity,digest
from mp_design import group_rows,tag


def mp_groups(full):
    """Keep whole MP connected components before conditioning on a repeated display."""
    rows=[project(r) for r in full]
    assert len({r['qid'] for r in rows})==len(rows)==5187
    all_groups=group_rows(rows)
    older=[(identity(block),block) for block in all_groups.values() if any(x['n']>3 for x in block)]
    assert len(older)==396
    older.sort(key=lambda t:tag('order',t[0]))
    galleries=[]
    for unit,(key,block) in enumerate(older):
        binning=defaultdict(list)
        for x in block:
            if 4<=x['n']<=20:binning[tuple(x['pages'])].append(x)
        for seq in sorted(binning,key=lambda p:tag('sequence',*p)):
            items=ordered(binning[seq])
            alias=distinct_requests(dict(items=items))
            records=[[] for _ in range(len(set(alias)))]
            for j,r in zip(alias,items,strict=True):
                records[j].append((r['file'],r['index'],r['qsha'],r['qid'],r['qlen']))
            assert all(row and len({z[2] for z in row})==1 for row in records)
            galleries.append(dict(index=len(galleries),unit=unit,seq=seq,records=records))
    assert len(galleries)==658
    return galleries


def mp_samples(full):
    groups=mp_groups(full)
    main=[v for v in groups if len(v['records'])>1]
    used=set(v['unit'] for v in main)
    texts={z[0][2] for v in main for z in v['records']}
    candidates=[v for v in groups if v['unit'] not in used and v['records'][0][0][2] not in texts]
    assert len(used)==341 and len(main)==398
    assert sum(len(g['records']) for g in main)==1918
    assert sum(len(g['seq']) for g in main)==4284
    assert sum(len(g['records'])*len(g['seq']) for g in main)==19213
    assert candidates
    # One disjoint singleton. Prefer the longest question on displays of 7 to 12 pages.
    best=max((v for v in candidates if 7<=len(v['seq'])<=12),
             key=lambda v:(v['records'][0][0][4],-v['index']))
    assert len(best['records'])==1
    return main,[best]


def load_mp(raw,smoke):
    """Keep a single compressed copy of each page. The label fields never leave the raw parser."""
    from mp_index import iterate
    selected=mp_samples(raw)[int(smoke)]
    need=defaultdict(set)
    index={};want=set()
    for row in selected:
        want.update(row['seq'])
        for group in row['records']:
            for file,j,qsha,qid,length in group:
                need[file].add(j)
                index[file,j]=qsha,qid,length,row['seq']
    words={};pics={}
    for metadata,q,images in iterate(need=need):
        key=(metadata['file'],metadata['index'])
        qsha,qid,length,seq=index.pop(key)
        assert metadata['qsha']==qsha==sha256(q.encode()).hexdigest()
        assert metadata['qid']==qid and len(q)==length
        assert tuple(metadata['pages'])==seq
        assert words.setdefault(qsha,q)==q
        for name,im in zip(seq,images,strict=True):
            assert pics.setdefault(name,im)==im
    assert not index and set(pics)==want
    return [(v['index'],v['unit'],tuple(pics[k] for k in v['seq']),
             tuple(words[group[0][2]] for group in v['records'])) for v in selected]


def load_external(root,inventory,smoke):
    from document_assets import roster
    rows=roster(root)
    active={r['sha'] for r in inventory['files'] if len(rows[r['index']]['questions'])>1}
    targets={v['sha'] for row in rows if len(row['questions'])>1 for v in row['questions']}
    assert len(active)==119 and len(targets)==475
    selection=[]
    for r in inventory['files']:
        i=r['index']
        words=tuple(q['text'] for q in rows[i]['questions'])
        if smoke:
            if i!=8:continue
            assert len(words)==1 and r['sha'] not in active and rows[i]['questions'][0]['sha'] not in targets
        elif len(words)<2:continue
        selection.append((i,i,r['pages'],words))
    assert len(selection)==(1 if smoke else 121)
    return selection


def key(text):
    assert text and text.strip() and all(s not in text for s in ('<|','|>'))
    return sha256(text.encode()).hexdigest()


def get_inputs(scope,root,index,inventory,smoke):
    assert scope in ('external','long')
    if scope=='external':return load_external(root,inventory,smoke)
    return load_mp(index,smoke)


def pixels(scope,root,entry):
    """Ordered images only, without document IDs, answers or question annotations."""
    from document_pdf import physical,describe
    from document_source import load
    i,unit,payload,words=entry
    if scope=='external':
        for expected,image in zip(payload,physical(load(root,i)),strict=True):
            assert describe(image)==expected
            yield image
    else:
        assert scope=='long'
        # Same resize as the fixed MP reader, imported here only for inference.
        from mp_run import resize
        for obj in payload:yield resize(obj)
