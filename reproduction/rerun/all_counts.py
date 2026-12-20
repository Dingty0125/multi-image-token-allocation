"""Recreate anonymous token-sequence equality and margin records for all nonempty counts."""
from collections import Counter
from pathlib import Path
import argparse
import os
from .neighbor import trace,verify_batch,pack as witness
from .score import checked,plan,read,score,digest,store_grade,inventory,check_modules
from analysis import all_counts as a
from analysis import neighbor as base
from neighbor_design import signature


def readout(work,cfg,histories,c):
    root=work/'wtfull3'
    uid,items=inventory(work,'photo','eval')[0][118]
    assert uid==cfg['key'] and items[1]['label'].strip().lower()=='no'
    assert cfg['target']==1 and cfg['answer_informed'] is True
    lookup={}
    def encode(y):
        trace(y,c)
        c['any_tie']+=int(min(y['gaps'])==0)
        c['first_tie']+=int(y['margin']==0)
        c['capped']+=int(y['capped'])
        q=signature(y)
        token=tuple(y['tokens'])
        idx,sig=lookup.setdefault(token,(len(lookup),q))
        assert sig==q
        v=score('photo',y['pred'],items[1])
        cell=[idx,v['correct'],v['strict'],int(y['capped']),y['margin'],min(y['gaps']),y['generated']]
        base.validate(cell)
        return cell
    out=[]
    for i,(v,original) in enumerate(zip(cfg['locked'],histories,strict=True)):
        key=v['source']
        assert key==('wtretest3','wtjoint3')[i]
        parent=work/key
        assert v['origin_hash']==digest(parent/'spec.json')
        assert v['permutations']==original['ranks']
        sides=v['sides']
        assert sides==([original['side']]*2 if i==0 else original['side'])
        base.geometry(v['permutations'],sides)
        affected=a.affected(sides)
        pairs=sorted(affected)
        orders=[]
        for f in (0,1):
            evidence=read(parent/f'checks{f}.json')['evidence']
            cells=[]
            for slot,lo in enumerate(range(0,len(pairs),32)):
                block=read(root/f'{i}{f}{slot:02d}.json')
                assert block['display']==f and block['source']==key and block['evidence']==evidence
                c['seconds']+=block['seconds']
                for y,pair in zip(block['rows'],pairs[lo:lo+32],strict=True):
                    assert tuple(y['counts'])==pair
                    physical=pair[::1-2*f]
                    w=sum(physical)
                    groups={}
                    for policy in base.POLS:
                        perms=v['permutations'][policy]
                        ids=tuple(sorted(384*(j^f)+u for j in (0,1) for u in perms[j][:pair[j]]))
                        assert len(ids)==w and (sum(s<384 for s in ids),sum(s>=384 for s in ids))==physical
                        groups.setdefault(ids,policy)
                    assert y['reps']==list(groups.values()) and len(groups)==2**len(affected[pair])
                    ids=list(groups)
                    verify_batch(y['paired'],ids,[[j,*physical] for j in range(len(ids))],
                                 'single' in y)
                    cell=dict(counts=y['counts'],paired=list(map(encode,y['paired']['answers'])))
                    if sum(pair) in a.WIDTHS or len(affected[pair])==2:
                        assert len(y['single'])==len(y['native'])==len(ids)
                        assert y['plain']['check']['visual']==w
                        more=dict(single=[],native=[],plain=list(map(encode,y['plain']['answers'])))
                        for choice,split,native in zip(ids,y['single'],y['native'],strict=True):
                            verify_batch(split,[choice],[[0,*physical]],True)
                            assert native['check']['visual']==w and len(native['answers'])==1
                            more['single'].append(encode(split['answers'][0]))
                            more['native'].append(encode(native['answers'][0]))
                        cell['extra']=more
                    else:
                        assert set(y)=={'counts','reps','paired'}
                    cells.append(cell)
            orders.append(cells)
        out.append(dict(source=key,sides=sides,ranks=original['ranks'],orders=orders))
    c['anonymous_classes']=len(lookup)
    return out


def pack(work):
    for job in plan(['wtfull3']):
        checked(job,work)
    histories=[witness(work,k) for k in ['wtretest3','wtjoint3']]
    c=Counter()
    evidence=readout(work,read(work/'wtfull3'/'spec.json'),histories,c)
    summary=a.report(evidence,histories)
    # Per display: two calls per candidate pair plus two extras at the intersection.
    # At six reference widths, and at the intersection, include three extra modes.
    assert sum(t['main_generations'] for t in summary)==6160
    assert c['generations']==6160+3*2*(11*2+11*2+4)
    return evidence,summary,c


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    check_modules()
    data,_,stats=pack(args.work)
    dest=args.work/'graded'/a.FULL.name
    store_grade(data,dest)
    assert base.load(dest)==data
    print(dest,stats)
