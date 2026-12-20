"""Rebuild every ranked set and pass-through coordinate without importing a model."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import math
import numpy as np
from analysis import balanced_inputs as a
from . import document_mix as old
from .score import masks
from .geometric import check_sha
from balanced_design import design,distinct,names


@lru_cache(None)
def tiled():
    # Greedy farthest-point coverage on a 9 x 9 patch with tile interleaving.
    xy=np.array([divmod(i,9) for i in range(81)])
    d=((xy[:,None,:]-xy[None,:,:])**2).sum(2)
    chosen=[40]
    while len(chosen)<81:
        minimum=d[:,chosen].min(1)
        minimum[chosen]=-1
        chosen.append(int(minimum.argmax()))
    order=tuple(i+81*j for i in chosen for j in range(5))
    assert sorted(order)==list(range(405))
    return order


def masks_at(src,m,n,extra):
    meta=src['metadata']
    if m=='s':
        weights=None
        expected=[list(tiled()),[405+i for i in tiled()]]
        visual=meta['vision']['visual']
    else:
        weights=meta['weights']
        expected=[[u+768*page for u in sorted(range(768),key=w.__getitem__,reverse=True)]
                  for page,w in enumerate(weights)]
        visual=meta['visual']
    assert len(visual)==len(expected)==2
    for k in visual:check_sha(k)
    assert src['plan']==masks(weights)
    tasks=design(n,weights,extra)
    costs=sorted(set(a.dp.menu(n))|set(extra))
    requested=a.ORIENT+tuple(map(a.width,costs))
    assert tuple(tasks)==requested==names(n,extra)
    for key,ids in tasks.items():
        if key in a.ORIENT:
            first,second=((336,48),(48,336),(384,0),(0,384))[a.ORIENT.index(key)]
        else:first=second=int(key[1:])//2
        assert ids==sorted(expected[0][:first]+expected[1][:second])==sorted(set(ids))
        assert len(ids)==first+second
    assert tasks['b384']==src['plan']['rows'][1] and tasks['b768']==src['plan']['equal']
    assert sum(len(tasks[a.width(j)]) for j in a.dp.spread(n))==384*(n+1)
    return visual,tasks


def fingerprint(z):
    return sha256(z.astype('<i8',copy=False).tobytes(order='C')).hexdigest()


def shape_map(src,q,m,tasks):
    meta=src['metadata']
    pack=q['pack']
    n=pack['full_len']
    if m=='s':
        prefix=meta['vision']['prefix']
        suffix=meta['vision']['suffix']
        token,k=Counter(prefix).most_common(1)[0]
        assert k==810 and len(prefix)==839 and token not in suffix
        assert n==len(prefix)+len(suffix)+q['words']
        z=np.tile(np.arange(n,dtype='<i8'),(3,1))
        vi=np.flatnonzero(np.asarray(prefix)==token)
        start=len(prefix)
    else:
        z=old.position(n)
        vi=np.r_[15:783,785:1553]
        start=1554
        assert n==start+q['words']+5
    real=pack['full_len']-len(vi)
    assert pack['pos_sha']==fingerprint(z) and pack['start']==vi[0] and pack['end']==z[0,-1]
    assert real>0 and vi[-1]<start and len(vi)==(810 if m=='s' else 1536)
    non=np.setdiff1d(np.arange(n),vi)
    ref=q['check']
    assert ref['cut']==start-len(vi)+384 and ref['seq']==real+384
    result={}
    for key,ids in tasks.items():
        kept=np.sort(np.r_[vi[ids],non])
        seq=real+len(ids)
        cut=start-len(vi)+len(ids)
        assert seq==len(kept)==len(set(kept))
        assert np.array_equal(kept[cut:],np.arange(start,n)) and kept[-1]==n-1
        full=fingerprint(z[:,kept])
        if m!='s':assert full==old.position_hash(pack,ids)
        result[key]=dict(cut=cut,seq=seq,pos=full,prefix=fingerprint(z[:,kept[:cut]]))
    return result,real


def check_gallery(src,g,answers,m,extra):
    key=[t['qsha'] for t in g['items']]
    u=list(dict.fromkeys(key))
    alias=[u.index(x) for x in key]
    n=len(u)
    assert alias==distinct(key)==answers['aliases']
    assert g['pages']==src['pages'] and len(answers['records'])==n
    visual,bank=masks_at(src,m,n,extra)
    assert visual==answers['visual'] and bank==answers['mask']
    prefixes={}
    for j,(ref,q,i) in enumerate(zip(g['items'],src['questions'],alias,strict=True)):
        first=alias.index(i)
        log=answers['records'][i]
        assert ref['qid']==q['qid'] and log['qid']==g['items'][first]['qid']
        assert q['question_sha']==log['question_sha']==key[j] and q['user_sha']==log['user_sha']
        assert q['pack']==log['pack']
        for name in ('question_sha','user_sha','ids_sha','input_sha'):check_sha(log[name])
        shapes,real=shape_map(src,q,m,bank)
        assert shapes==log['shapes'] and set(log['answers'])==set(shapes)
        for name,v in shapes.items():assert prefixes.setdefault(name,v['prefix'])==v['prefix']
        yield ref,q,log,real,j==first


def trace(row,eos):
    old.valid(row,eos)
    assert type(row['capped']) is bool and row['pred']==row['pred'].strip()
    assert set(row)=={'tokens','top','gaps','margin','generated','capped','pred'}
    assert row['margin']==row['gaps'][0]
    for tok,pair,gap in zip(row['tokens'],row['top'],row['gaps'],strict=True):
        assert len(pair)==2 and pair[0]!=pair[1]
        assert all(type(v) is int and v>=0 for v in pair)
        assert math.isfinite(gap) and gap>=0
        # A tied maximum may contain more than two IDs. Argmax takes the first.
        if gap>0:assert pair[0]==tok
        else:assert tok<=min(pair)
    return row


def controls(rec,prior,eos,smol):
    dev=rec['controls']
    assert dev['reverse']==rec['answers'] and len(dev['reverse'])==26
    assert dev['single_sha']==rec['input_sha']
    dense=trace(dev['dense'],eos)
    manual=trace(dev['manual'],eos)
    assert prior['dense'].items()<=dense.items()
    x=dev['stock']
    assert x['generated']==x['manual']==manual['tokens'] and x['same'] and x['top1']
    assert x['exact_vision'] and x['visual_cos']>.999 and x['cos']>.99 and x['max_abs']>=0
    assert x['official_x']==x['manual_x']==dev['stock_sha'] and x['ids']==rec['ids_sha']
    assert x['pred'].items()<=manual.items()
    assert sorted(x['eos'])==eos and len(x['steps'])==len(x['generated'])
    for k in ('single_sha','stock_sha'):check_sha(dev[k])
    if smol:assert dense==manual and dev['stock_sha']==dev['single_sha']
    return dict(first_match=True,cos=x['cos'],max_abs=x['max_abs'],stock_length=manual['generated'],
                stock_cap=manual['capped'],features_changed=dev['stock_sha']!=dev['single_sha'],
                text_changed=manual['pred']!=dense['pred'],tokens_changed=manual['tokens']!=dense['tokens'],
                reverse=26,matched_dense=True)
