"""Authenticate 3B visual masks, freeze per-page decisions and then attach a score order."""
from pathlib import Path
import argparse, math, os, re
from analysis import page_only_inputs as fixed
from . import page_requests as request
from .score import read,digest,item,store_grade,masks,plan,checked
from . import same_pages as original

RAW='page_features.json.gz'
JOB='mppeval3'
link=fixed.pages.link


def checked_pair(w,meta,mask,view):
    assert len(w)==len(meta['visual'])==len(meta['vision'])==len(view)==2
    assert mask==masks(w)
    pair=[]
    for j,(v,a,pic) in enumerate(zip(w,meta['vision'],view,strict=True)):
        assert len(v)==768 and abs(math.fsum(v)/768-1)<3.e-5
        assert a['layer']==31 and abs(a['mean']-1)<3.e-5
        assert re.fullmatch(request.px.SHA,a['order_sha'])
        assert re.fullmatch(request.px.SHA,meta['visual'][j])
        rank=sorted(range(768),key=lambda i:(-v[i],i))
        for n,row in zip((48,192,336,384,0),mask['rows'],strict=True):
            k=n if not j else 384-n
            assert [i%768 for i in row if i//768==j]==sorted(rank[:k])
        assert [i%768 for i in mask['preview'][j]]==sorted(rank[:192])
        pair.append(dict(weights=fixed.packed(v),axes=pic['axes']))
    norm=[x for v in w for x in fixed.normalized(v)]
    for menu,(u,v) in {'ratio':(2,0),'one':(3,4)}.items():
        scores=[math.fsum(norm[i] for i in mask['rows'][j]) for j in (u,v)]
        decision=fixed.pair(pair,menu)['saliency']
        gap=scores[0]-scores[1]
        assert abs(decision['gap']-gap)<1e-14
        assert (decision['first'],decision['tie'])==(int(gap>=0),int(gap==0))
    return pair


def extract(work):
    """Digest and gallery identifiers are used for alignment only, outside the choice function."""
    for job in plan([JOB]):checked(job,work)
    s=read(work/JOB/'spec.json')
    assert (s['model'],s['split'],s['smoke'],s['blocks'],s['galleries'],s['questions'])==('3b','eval',False,173,184,834)
    opts=request.validate(work)
    parts,_=request.inventory(work)
    pixels={tuple(u['input'] for u in pair):pair for pair in opts['pairs']}
    records={}
    orig=[]
    for i,component in enumerate(parts):
        f=item(work,JOB,i)
        data=read(f)
        assert component['key']==data['key']
        for a in data['galleries']:
            key=tuple(a['pages'])
            assert key not in records and key in pixels
            records[key]=(data['key'],a['metadata'],a['plan'],digest(f))
        orig.extend((component['key'],tuple(g['pages'])) for g in component['galleries'])
    assert len(orig)==len(records)==len(pixels)==184
    seen={}
    out=[]
    inputs=[]
    for code,key in orig:
        group,meta,mask,src=records[key]
        assert group==code
        w=meta['weights']
        pair=checked_pair(w,meta,mask,pixels[key])
        for k,y in zip(key,pair,strict=True):assert seen.setdefault(k,y)==y
        inputs.append([code,key,src,link.digest([meta,mask])])
        out.append(pair)
    assert len(seen)==opts['unique_pages']==368
    decisions=fixed.decisions(out)
    return dict(version=1,pairs=out,decisions=decisions,
                provenance=dict(order=link.digest(inputs),pixels=digest(work/request.OUTPUT),
                                sources=digest(work/JOB/'spec.json'),decisions=link.digest(decisions),
                                numeric=link.digest(out)))


def freeze(work):
    z=extract(work)
    store_grade(z,work/RAW)
    assert link.read(work/RAW)==z
    print('Sealed page-only decisions',digest(work/RAW),z['provenance'])


def bind(work,root):
    prior=link.read(work/RAW)
    assert prior==extract(work)
    parts,_=request.inventory(work)
    # Rebuild from ordered page digests, originals and text digests after freezing.
    parent=original.generate(work,root)
    assert parent==fixed.pages.read(root)
    indexed={(t['gallery'],t['iteration']):t for t in parent['rows']}
    assert len(indexed)==834
    group_id={v:i for i,v in enumerate(sorted(p['key'] for p in parts))}
    decision_hash=link.digest(prior['decisions'])
    coords={}
    aliases={}
    for i,p in enumerate(parts):
        for a in read(item(work,JOB,i))['galleries']:
            for j,t in enumerate(a['questions']):
                key=(tuple(a['pages']),t['qid'])
                assert key not in coords
                coords[key]=(p['key'],j,t['question_sha'])
    display=0
    n=0
    for p in parts:
        for g in p['galleries']:
            for j,who in enumerate(g['items']):
                key=tuple(g['pages'])
                assert coords[(key,who['qid'])]==(p['key'],j,who['qsha'])
                r=indexed[(display,j)]
                assert r['group']==group_id[p['key']] and r['target']==who['page']
                alias=aliases.setdefault((key,who['qsha']),r['input'])
                assert alias==r['input']
                n+=1
            display+=1
    assert display==184 and n==len(coords)==834
    assert len(set(aliases.values()))==len(aliases)==831
    z=dict(version=1,pairs=prior['pairs'],parent=link.digest(parent))
    assert decision_hash==link.digest(fixed.decisions(z['pairs']))
    store_grade(z,root/fixed.FILE)
    x,y=fixed.read(root)
    assert x==parent and y==prior['decisions']
    print('Checked 184 displays and 834 rows',decision_hash,link.digest(z))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','bind'))
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    if args.phase=='freeze':freeze(args.work)
    else:bind(args.work,args.work/'graded')
