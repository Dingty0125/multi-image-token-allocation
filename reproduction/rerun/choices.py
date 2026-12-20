"""Export anonymized cue logits and cue log likelihoods without answer or source annotations."""
import argparse
import math
from pathlib import Path
from .score import checked,plan,item,read,parse,inventory,request,request_choice,store_grade
from analysis import choices


def strip(block):
    # Keep only signals and the visible cue order. Never read answer or target fields.
    pairs=[]
    for order in block['orders']:
        if len(order['prompts'])!=4:raise ValueError('expected two cues with both polarities')
        for k in (0,2):
            p,q=order['prompts'][k:k+2]
            assert p['name']==q['name'] and not p['neg'] and q['neg']
            pairs.append(order['signals'][p['name']])
    assert len(pairs)==4
    return pairs


def export(root,key):
    if key not in choices.NAMES:raise KeyError(key)
    for task in plan([key]):checked(task,root)
    n=choices.NAMES[key]//8
    photo=key.startswith('ph')
    ordered=[]
    for j in range(n):
        block=read(item(root,key,j))
        selected=[]
        for signal in strip(block):
            if photo:
                rec=signal['yn']
                data=rec['yes_no']
                assert [y-z for y,z in data]==rec['scores']
            else:
                rec=signal['ll']
                data=rec['scores']
                exact=[math.fsum(per)/len(per) for per in rec['logp']]
                assert all(abs(v-w)<max(1.e-5,1.e-6*abs(w)) for v,w in zip(exact,data,strict=True))
                for neg in (True,False):
                    assert choices.direction(exact,neg)==choices.direction(data,neg)
            assert rec['visual']==96
            selected.append(data)
        ordered.append((block['key'],selected))
    assert len(set(q for q,_ in ordered))==n
    return [s for _,values in sorted(ordered) for s in values]


def verify_inputs(root,key,selected):
    # Compare against the original visible cue sentences only after the decisions are fixed.
    src='photo' if key.startswith('ph') else 'cord'
    split='train' if key.startswith('rk') else 'eval'
    tasks,_,idx=inventory(root,src,split)
    assert idx==read(root/key/'spec.json')['index']
    actual=[]
    for i,(uid,items) in enumerate(tasks):
        data=read(item(root,key,i))
        assert uid==data['key']
        picks=[]
        for f,order in enumerate(data['orders']):
            assert order['flip']==f
            for j,p in enumerate(order['prompts']):
                text=request(src,items,*divmod(j,2))
                assert parse(text)==(src,p['name'],p['neg'])
                picks.append(request_choice(text,order['signals']))
        actual.append((uid,picks))
    assert selected==[x for _,row in sorted(actual) for x in row]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    root=args.work
    table={k:export(root,k) for k in choices.NAMES}
    dest=root/'graded'/'cue_scores.json.gz'
    store_grade(table,dest)
    assert table==choices.load(dest)
    for k,rows in table.items():
        selected,ties=choices.decode(k,rows)
        verify_inputs(root,k,selected)
        print(k,len(selected),'decisions',ties,'tied score pairs')
    if args.require_identical:assert table==choices.load(choices.DATA/dest.name)


if __name__=='__main__':main()
