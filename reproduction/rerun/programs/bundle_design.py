"""Constructed reference-binding families on disjoint, deterministic ChartQA blocks."""
from collections import Counter
from design import design,code
from vtc.data import group_items

FORMATS=('skip','short','reverse','colors')
COMBOS=((0,0),(0,1),(1,0),(1,1))

def tasks(cache,split,panels,reverse_order=False,limit=0,offset=0):
    assert panels in (1,2) and split in ('dev','test')
    cases=design(cache,split)
    if limit:cases=cases[offset:offset+limit]
    else:cases=cases[offset:]
    out=[]
    for parent,hw,b in cases:
        if panels==1:
            groups=[tuple(p[::-1] if reverse_order else p) for p in b]
        else:
            j=1 if reverse_order else 0
            groups=[(b[0][j],b[1][j])]
        out.append((parent,hw,groups))
    return out

def statement(qpair,panels,fmt,a,b):
    assert fmt in FORMATS
    names=('red','blue') if fmt=='colors' else ('A','B')
    suffix=''
    if fmt=='skip' or fmt=='colors':
        suffix=f'Skip question {names[1-b]}. Answer question {names[b]} with a single word or phrase.'
    elif fmt=='reverse':
        suffix=f'Answer only question {names[b]}. Ignore question {names[1-b]}. Give a single word or phrase.'
    elif fmt=='short':
        suffix=f'Answer only question {names[b]} with a single word or phrase.'
    slots=[]
    for i,item in enumerate(qpair):
        where=f' (chart {i+1})' if panels==2 else ''
        slots.append(f'Question {names[a^i]}{where}: {item.question}')
    text='\n'.join(slots+[suffix])
    return text

def prompts(qpair,panels,fmt):
    return [statement(qpair,panels,fmt,*ab) for ab in COMBOS]

def proof(ids,fmt):
    # Check encoded prompts, independently of how the text was constructed.
    assert len(ids)==4 and len(set(map(len,ids)))==1
    n=len(ids[0])
    switches=[]
    for i,(a,b,c,d) in enumerate(zip(*ids)):
        if a==b==c==d:continue
        if a==b and c==d:s=0
        elif a==c and b==d:s=1
        else:raise AssertionError(('not a rectangle',fmt,i))
        switches.append((s,i))
    assert [s for s,i in switches]==([0,0,1] if fmt=='short' else [0,0,1,1]),switches
    assert Counter(ids[0])==Counter(ids[2]) and Counter(ids[1])==Counter(ids[3])
    if fmt!='short':assert Counter(ids[0])==Counter(ids[1])
    # A transparent resolver using only the selector's token sequence and a fixed template.
    # It compares a single request label to the labels attached to question slots.
    label_slot=2 if fmt in ('short','reverse') else 3
    resolved=[]
    for row in ids:
        mapping=[row[i] for _,i in switches[:2]]
        requested=row[switches[label_slot][1]]
        resolved.append(mapping.index(requested))
    assert resolved==[a^b for a,b in COMBOS]
    return dict(n=n,switches=[i for _,i in switches],positions=[s for s,i in switches],resolved=resolved)

def format_check(cache):
    from transformers import AutoTokenizer
    from vtc.data import MODELS,root_for
    import hashlib,json
    for model in MODELS:
        tok=AutoTokenizer.from_pretrained(root_for(cache,MODELS[model]),local_files_only=True,use_fast=False)
        encode=lambda t:tok(t,add_special_tokens=False).input_ids
        # Dev and test use disjoint images, no labels are needed.
        for panels in (1,2):
            for split in ('dev','test'):
                cases=tasks(cache,split,panels)
                lens=[]
                digest=hashlib.sha256()
                counts=Counter()
                for parent,hw,groups in cases:
                    for qpair in groups:
                        for fmt in FORMATS:
                            ids=[encode(t) for t in prompts(qpair,panels,fmt)]
                            a=proof(ids,fmt)
                            digest.update(json.dumps(ids).encode())
                            lens.append(a['n'])
                            counts[fmt]+=1
                print(json.dumps(dict(model=model,panels=panels,split=split,cases=counts,max_len=max(lens),min_len=min(lens),sha256=digest.hexdigest())),flush=True)
if __name__=='__main__':
    import sys
    format_check(sys.argv[1])
