"""Read a fixed menu of paired responses on the original two-page inputs."""
from collections import defaultdict
import math
from . import checked_preview as link, grids, preview_width, preview

DATA=grids.ROOT/'data'
FILE='same_pages.json.gz'
MODELS=('3','7','s')
ROUTES=('small','large')
ARMS=('ratio','one','O','E','M','C','H')
PAIR={'O':(8,0),'E':(9,10),'M':(5,3),'C':(7,1),'H':(11,12)}
COLUMNS=['ordinary','balanced','paid']+[f'{m}{p}' for m in ARMS for p in (0,1)]
WIDTH=len(COLUMNS)
assert WIDTH==17 and list(PAIR)==list(ARMS[2:])


def grid_path(root,m):
    p='mppeval'+m+'.json.gz'
    # The regrading command writes to work/graded. The shipped files have their own folder.
    return root/'grids'/p if (root/'grids'/p).is_file() else root/p


def order(root):
    validated=link.check(root)['ordered']
    manifest={k:validated[k] for k in ('preview/pweval3.json.gz','execution/repeats.json.gz')}
    manifest.update({m:link.digest(grids.load(grid_path(root,m))) for m in MODELS})
    return manifest


def compare(z,row):
    """Physical columns use the same ordering regardless of routing."""
    assert len(z['score'])==len(z['exact'])==len(z['cap'])==len(z['tie'])==WIDTH
    assert set(z)=={'score','exact','cap','tie','literal'}
    assert set(z['cap']+z['tie']+z['exact'])<={0,1}
    assert all(math.isfinite(v) and (v==0 or .5<=v<=1) for v in z['score'])
    assert all(e==int(v==1) for v,e in zip(z['score'],z['exact'],strict=True))
    assert z['score'][0]==row['plain'][1]
    assert z['score'][2]==row['baseline'][1] and z['exact'][2]==row['equal_exact']
    assert z['score'][3:7]==[row['plain'][j] for j in (2,0,3,4)]
    for f in ('score','exact','cap'):
        assert z[f][1]==row[f][4]
        assert z[f][7:]==[row[f][i] for pair in PAIR.values() for i in pair]
    prev=-1
    for j,s in z['literal']:
        assert type(j) is int and prev<j<WIDTH and .5<=s<=1 and z['score'][j]==z['exact'][j]==0
        prev=j


def check(z,root):
    assert z['version']==1 and z['digests']==order(root) and z['columns']==COLUMNS
    previous=link.read(root/'execution/repeats.json.gz')
    assert z['duplicates']==[v['rows'] for v in previous['duplicates']]
    assert previous['signatures']==831 and len(z['duplicates'])==3
    cues=preview_width.read(root/'preview/pweval3.json.gz')['examples']
    rows=z['rows']
    assert len(rows)==834
    grids0={m:grids.load(grid_path(root,m)) for m in MODELS}
    token_classes={m:defaultdict(list) for m in MODELS}
    seen=defaultdict(set)
    inputs=defaultdict(list)
    for i,(r,u) in enumerate(zip(rows,cues,strict=True)):
        assert set(r)=={'group','gallery','iteration','target','small','large','readers','input'}
        assert r['target']==u['annotated'] and r['group']==u['group']
        for v in ROUTES:assert r[v]==u[v]
        assert set(r['readers'])==set(MODELS)
        seen[r['gallery']].add(r['group'])
        inputs[r['input']].append(i)
        for m in MODELS:
            y=grids0[m]['examples'][i]
            assert (r['group'],r['gallery'],r['iteration'])==(y['group'],y['display'],y['iteration'])
            assert (r['target'],r['large'])==(y['annotated'],y['slot'])
            token_classes[m][y['input_group']].append(i)
            compare(r['readers'][m],y)
    assert sorted(seen)==list(range(184)) and all(len(u)==1 for u in seen.values())
    assert sorted(inputs)==list(range(831)) and [v for v in inputs.values() if len(v)>1]==z['duplicates']
    for a,b in z['duplicates']:
        for key in ('group','gallery','input','small','large'):assert rows[a][key]==rows[b][key]
    for groups in token_classes.values():
        assert sorted(groups.values())==sorted(inputs.values())
    assert set(z['counts'])==set(MODELS) and set(z['duplicate_changes'])==set(MODELS)
    for m in MODELS:
        rec=[r['readers'][m] for r in rows]
        c=z['counts'][m]
        assert c['calls']==len(rec)*WIDTH and 0<=c['blank']<=c['calls']
        assert sum(len(q['literal']) for q in rec)==c['new_score']<=c['sentinel']<=c['calls']-c['blank']
        assert sum(int(s==1.) for q in rec for _,s in q['literal'])==c['new_exact']
        assert sum(sum(int(t==.5) for t in q['score']) for q in rec)==c['half']
        for f in ('tie','cap'):assert sum(sum(q[f]) for q in rec)==c[f]
        assert c['cap']<=c['length32']<=c['calls']
        assert sum(sum(t*u for t,u in zip(r['tie'],r['cap'],strict=True)) for r in rec)==c['overlap']
        assert len(z['duplicate_changes'][m])==3
        for change in z['duplicate_changes'][m]:
            assert sorted(set(change))==change and set(change)<=set(range(WIDTH))
    if (root/'preview.json.gz').exists():
        assert preview.replay(root/'preview.json.gz')==[r['large'] for r in rows]
    return z


def read(root=DATA):
    if not __debug__:raise RuntimeError('assertions required')
    return check(link.read(root/FILE),root)
