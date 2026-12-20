"""Anonymous cue directions, partner laws and reader call identities."""
import gzip,json,math
from pathlib import Path
from . import ri

DATA=ri.DATA.parent/'cue'
FILENAME='cue-actions.json.gz'
READERS=('3','7')
MENUS=('SG','Hard')
FIXED=('SS','GG','RR','Pool')
ACT=('SG','GS','R0','R1')+FIXED
LAWS=('L','C','T')
N=186
COLS=tuple(ri.INDEX['W.384.'+k] for k in ACT)


def direction(scores,negative):
    assert len(scores)==2 and all(map(math.isfinite,scores))
    a,b=scores
    return int(b<a if negative else b>a)


def matching(cues):
    """Cues are visible (word, polarity) pairs in arbitrary input order."""
    assert len(cues)==len(set(cues))==4
    assert len({word for word,_ in cues})==2 and {n for _,n in cues}=={0,1}
    maps={k:[] for k in LAWS}
    for word,neg in cues:
        for label,same,opposite in [('L',True,True),('C',False,True),('T',False,False)]:
            j,=[j for j,(w,b) in enumerate(cues) if (w==word)==same and (b!=neg)==opposite]
            maps[label].append(j)
    for i in range(4):
        assert {maps[k][i] for k in LAWS}==set(range(4))-{i}
        for k in LAWS:assert maps[k][maps[k][i]]==i
    return maps


def second(first,request,scores,rule):
    """The first query's long scores and two visible cue clauses suffice."""
    assert rule in ('repeat','apply','flip')
    side=direction(scores,first[1])
    if first[0]!=request[0] or rule=='repeat':return side
    if rule=='apply':return direction(scores,request[1])
    return side^int(first[1]!=request[1])


def check(obj,grades):
    assert obj['version']==1 and tuple(obj['columns'])==ACT and len(obj['displays'])==2*N
    assert set(grades)==set(READERS)
    for m in READERS:
        assert grades[m]['name']=='ritrain'+m and len(grades[m]['examples'])==N*8
    mismatches=0
    for i,v in enumerate(obj['displays']):
        assert (v['group'],v['order'])==divmod(i,2)
        assert len(v['cues'])==2 and len(v['rows'])==4
        ids=[(r['cue'],r['negative']) for r in v['rows']]
        assert ids==[divmod(j,2) for j in range(4)]
        partners=matching(ids)
        assert partners==v['partners']
        for c,x in enumerate(v['cues']):
            assert x['long'][0]!=x['long'][1] and type(x['steps']) is int and x['steps']>0
            if i%2:
                old=obj['displays'][i-1]['cues'][c]
                assert x['steps']==old['steps']
                for item in ('long','short'):assert x[item]==old[item][::-1]
        for j,r in enumerate(v['rows']):
            c,b=ids[j]
            long=direction(v['cues'][c]['long'],b)
            direction(v['cues'][c]['short'],b)
            mismatches+=int(long!=(c^b^(i%2)))
            assert type(r['reader_text']) is int and r['reader_text']>23
            assert set(r['outputs'])==set(READERS)
            for m in READERS:
                y=grades[m]['examples'][4*i+j]
                assert (y['group'],y['display'],y['prompt'])==(i//2,i%2,j)
                assert y['slot']==long and y['annotated']==(c^b^(i%2))
                h=r['outputs'][m]
                assert len(h['generated'])==len(ACT) and all(type(q) is int and 1<=q<=24 for q in h['generated'])
                for a,u in zip(COLS,h['generated'],strict=True):
                    if y['cap'][a]:assert u==24
                for name in ('text','sequence','amount'):
                    assert len(h[name])==2 and set(h[name])<={0,1}
                for k in range(2):
                    left,right=COLS[2*k:2*k+2]
                    assert h['amount'][k]<=h['text'][k]<=h['sequence'][k]
                    assert int(y['score'][left]!=y['score'][right])<=h['amount'][k]
                    assert int(y['exact'][left]!=y['exact'][right])<=h['text'][k]
                    assert int(h['generated'][2*k]!=h['generated'][2*k+1])<=h['sequence'][k]
    assert mismatches==16


def read(base=DATA.parent):
    obj=json.loads(gzip.decompress((base/DATA.name/FILENAME).read_bytes()))
    grades={m:ri.read(base/'ri'/('ritrain'+m+'.json.gz')) for m in READERS}
    check(obj,grades)
    return obj,grades
