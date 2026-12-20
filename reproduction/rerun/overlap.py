"""Summarize repeated receipt menu strings without saving any string or item identifier."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
from .score import inventory,store_grade
from menu_design import canonical


def export(work):
    pairs = {}
    strings = {}
    cue = {}
    used = set()
    for name,size in [('dev',39),('eval',36),('train',186)]:
        p = sorted(inventory(work,'cord',name)[0])
        assert len(p)==size
        ids = {z['uid'] for _,g in p for z in g}
        assert len(ids)==2*size and ids.isdisjoint(used)
        used.update(ids)
        pairs[name] = p
        strings[name] = [{canonical(t) for row in g for t in row['items']
                          if len(canonical(t))>=6} for _,g in p]
        cue[name] = [{canonical(row['query']) for row in g} for _,g in p]
        assert all(len(c)==2 and c.issubset(s) for c,s in zip(cue[name],strings[name],strict=True))
        assert len(set().union(*cue[name]))==size*2
    all_cues = {k:set().union(*v) for k,v in cue.items()}
    all_strings = {k:set().union(*v) for k,v in strings.items()}
    reference_queries = all_cues['dev'] | all_cues['eval']
    reference_items = all_strings['dev'] | all_strings['eval']
    counts = {
        name:dict(cue_to_cue=len(all_cues['train'] & all_cues[name]),
                  cue_to_item=len(all_cues['train'] & all_strings[name]),
                  item_to_cue=len(all_strings['train'] & all_cues[name]),
                  item_to_item=len(all_strings['train'] & all_strings[name]))
        for name in ('dev','eval')}
    n = len(pairs['train'])
    neighbors = defaultdict(set)
    for i in range(n):
        for j in range(i):
            if strings['train'][i] & strings['train'][j]:
                neighbors[i].add(j)
                neighbors[j].add(i)
    components = [-1]*n
    for i in range(n):
        if components[i]>=0:
            continue
        todo = {i}
        while todo:
            k = todo.pop()
            if components[k]<0:
                components[k] = i
                todo.update(neighbors[k])
    rows = []
    for i,(q,t) in enumerate(zip(cue['train'],strings['train'],strict=True)):
        clean = t.isdisjoint(reference_items)
        rows.append([i,int(q.isdisjoint(reference_queries)),int(clean),
                     int(clean and not neighbors[i]),components[i]])
    return dict(sizes={k:len(v) for k,v in pairs.items()},
                counts=counts,fields=['group','cue','menu','isolated','component'],rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    result=export(a.work)
    store_grade(result,a.work/'graded'/'overlap.json.gz')
    if a.require_identical:
        from analysis.overlap import read
        assert read()==result
    print(result['sizes'],result['counts'])
