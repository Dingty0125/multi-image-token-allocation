"""Independently regenerate the choice-only table from per-token question probabilities."""
from collections import defaultdict
import argparse
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from analysis.preview import FILE,choose
from .score import read,checked,plan,digest,store_grade

def tag(*args):
    return sha256('|'.join(map(str,(261216,'native_doc',*args))).encode()).hexdigest()

def design(rows):
    # Recompute connected components with an explicit incidence graph.
    by_key=defaultdict(list)
    left=set()
    for i,r in enumerate(rows):
        assert set(r)=={'doc','page_ids','pages','n','qid','qlen'}
        by_key['doc',r['doc']].append(i)
        for p in r['page_ids']:by_key['page',p].append(i)
        for p in r['pages']:by_key['digest',p].append(i)
        assert r['n']==len(r['page_ids'])==len(r['pages'])
        left.add(i)
    links=[set() for _ in rows]
    for ids in by_key.values():
        for i in ids[1:]:
            links[ids[0]].add(i)
            links[i].add(ids[0])
    excluded=0;output={}
    while left:
        a=left.pop();stack=[a];all_=[a]
        while stack:
            i=stack.pop()
            for j in links[i]:
                if j in left:left.remove(j);stack.append(j);all_.append(j)
        vs=[rows[i] for i in all_]
        if any(4<=r['n']<=20 and r['qlen']>0 for r in vs):
            excluded+=sum(r['n']==2 for r in vs)
            continue
        h=tag('component',*sorted(r['qid'] for r in vs))
        galleries=defaultdict(list)
        for r in vs:
            if r['n']==2 and r['qlen']>0:
                galleries[tuple(r['pages'])].append(r['qid'])
        if galleries:
            assert h not in output
            output[h]=[(p,sorted(q,key=lambda k:tag('question',k)))
                       for p,q in sorted(galleries.items(),key=lambda t:tag('sequence',*t[0]))]
    return sorted(output.items(),key=lambda t:tag('order',t[0])),excluded

def decisions(data):
    def means(pair):
        assert len(pair)==2 and len(pair[0])==len(pair[1])>0
        assert all(math.isfinite(x) and x<=0 for row in pair for x in row)
        return [math.fsum(page)/len(page) for page in pair]
    return {qid:means(array) for qid,array in data.items()}

def reconstruct(root):
    for task in plan(['mppeval3']):
        checked(task,root)
    path=root/'mp_data/index.json'
    assert digest(path)==read(root/'mppeval3'/'spec.json')['index']
    # This projection has neither the answer page nor a flag for the existence of labels.
    allowed=('doc','page_ids','pages','n','qid','qlen')
    rows=[{k:r[k] for k in allowed} for r in read(path)['rows']]
    order,excluded=design(rows)
    assert len(order)==173 and excluded==106
    coordinates={};arrays={};details={}
    ng=0
    for i,(key,groups) in enumerate(order):
        record=read(root/'mppeval3'/f'{i:04d}.json')
        assert key==record['key']
        for j,((p,uids),gallery) in enumerate(zip(groups,record['galleries'],strict=True)):
            assert tuple(gallery['pages'])==p
            ng+=1
            for k,(uid,item) in enumerate(zip(uids,gallery['questions'],strict=True)):
                assert item['qid']==uid and uid not in arrays
                ll=item['signals']['ll']
                arrays[uid]=ll['logp']
                details[uid]=ll
                coordinates[uid]=(key,j,k)
    assert len(arrays)==len(coordinates)==834 and ng==184
    # Only per-token log probabilities, no reference, recorded score, rank or answer.
    lookup=decisions(arrays)
    ordered=sorted(lookup,key=coordinates.__getitem__)
    values=[lookup[k] for k in ordered]
    slots=[choose(pair) for pair in values]
    # Check the recorded choices and numerical stability only after all new decisions exist.
    delta=max(abs(x-y) for u in ordered for x,y in zip(lookup[u],details[u]['scores']))
    gap=min(abs(a-b) for a,b in values)
    if any(choose(details[k]['scores'])!=d or details[k]['rank'][0]!=d
           for k,d in zip(ordered,slots,strict=True)):
        raise ValueError('per-token reconstruction changed a choice')
    return values,dict(rows=len(rows),two_page=sum(v['n']==2 for v in rows),excluded=excluded,
                       groups=len(order),galleries=ng,choices=len(slots),first=slots.count(0),
                       second=slots.count(1),minimum_gap=gap,max_rounding_difference=delta)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    values,counts=reconstruct(a.work)
    dst=a.work/'graded'/'preview.json.gz'
    store_grade(values,dst)
    print(json.dumps(counts,indent=2))
    if FILE.is_file():
        old=json.loads(gzip.decompress(FILE.read_bytes()))
        print('Changed decisions',sum(choose(x)!=choose(y) for x,y in zip(values,old,strict=True)))
        print('Matches all archived numeric pairs',old==values)
        if a.require_identical and old!=values:
            raise ValueError('new log probabilities differ from the stored values')
    elif a.require_identical:
        raise FileNotFoundError(FILE)
if __name__=='__main__':main()
