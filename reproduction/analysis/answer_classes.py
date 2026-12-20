"""Count two-answer switches using anonymous equality relations for each request."""
import gzip,json
from . import joint_traces
from .joint_traces import r


def encode(v):
    seen={}
    return [seen.setdefault(a,len(seen)) for a in v]


def validate(seq,size):
    assert len(seq)==size and all(type(x) is int and x>=0 for x in seq)
    assert seq==encode(seq)


def test_pair(xs,ids,bits):
    """Both endpoints already match across the widths. Input order is BMCO at low then high."""
    assert len(xs)==len(bits)==16 and len(ids)==8
    assert all(bits[j]==0 and bits[j+3]==1 for j in range(0,16,4))
    assert len(set(xs[::4]))==len(set(xs[3::4]))==1 and xs[0]!=xs[3]
    again=xs[:8]==xs[8:]
    correct=again and all(w==xs[3] for w,h in zip(xs,bits) if h)
    only=correct and all(w==xs[0] for w,h in zip(xs,bits) if not h)
    replay=only and encode(ids)==bits[8:]
    return (True,again,correct,only,replay)


def open_file(name,m):
    path=r.switches.PATH/(name+m+'.json.gz')
    return json.loads(gzip.decompress(path.read_bytes()))


def report(m):
    raw=open_file('outputs',m)
    ref=open_file('joint',m)
    assert raw['reader']==ref['reader']==m and raw['arms']=='BMCO'
    assert raw['order']==ref['order']==['f1','n1','n4']
    old=r.rates.read(r.rates.DATA/('rktrain'+m+'.json.gz'))
    new=r.strength.read(r.strength.DATA/('skytrain'+m+'.json.gz'))
    coord=r.layouts.aligned(old,new)
    verified=joint_traces.summary(m)
    out={}
    for grade in ('score','exact'):
        for lo,kind in enumerate(('fixed','native')):
            key=grade+'.'+kind
            groups={k:[] for k in ('endpoints','paired','correct','two','replay')}
            for j,(a,b,labels,prior) in enumerate(zip(old['examples'],new['examples'],
                                                raw['labels'],ref['classes'],strict=True)):
                decoded,ids=labels
                validate(decoded,24)
                validate(ids,12)
                assert all(encode(decoded[q::4])==t for q,t in zip((0,3),prior,strict=True))
                assert all(len({t for u,t in zip(ids,decoded[12:]) if u==h})==1 for h in set(ids))
                names=[z+'.'+(u if u=='B' else u+'14.'+str(a['slot'])) for z in raw['order'] for u in 'BMCO']
                index=[i for i in range(12) if i//4 in (lo,2)]
                vec=[]
                flags=[]
                for h,(obs,f) in enumerate(((a,'tie'),(b,'any_tie'))):
                    columns=[coord[n][h] for n in names]
                    assert len(set(columns))==12
                    for c in columns:
                        vec.append(int(obs[grade][c]))
                        flags.append(int(obs['cap'][c] or obs[f][c]))
                assert all(len({t for w,t in zip(decoded,vec) if w==h})==1 for h in set(decoded))
                used=index+[q+12 for q in index]
                chosen=[decoded[q] for q in used]
                bits=[vec[q] for q in used]
                if any(flags[q] for q in used):continue
                if set(bits[::4])!={0} or set(bits[3::4])!={1}:continue
                if len(set(chosen[::4]))>1 or len(set(chosen[3::4]))>1:continue
                signs=[(bits[i+1]-bits[i+2]) for i in (0,4,8,12)]
                label='forward' if signs==[-1,1]*2 else 'backward' if signs==[1,-1]*2 else 'other'
                for ok,k in zip(test_pair(chosen,[ids[q] for q in index],bits),groups,strict=True):
                    if ok:groups[k].append((j,label,a['slot']!=a['annotated'],a['same_total']))
            def cells(group,t):
                roster=[(i,a,b) for i,k,a,b in group if k==t or t=='double']
                return dict(n=len(roster),pairs=len({i//8 for i,_,_ in roster}),
                            same_amount=sum(int(b) for i,a,b in roster),wrong_route=sum(int(a) for i,a,b in roster))
            data={k:{t:cells(v,t) for t in ('double','forward','backward','other')} for k,v in groups.items()}
            for t,z in verified[key]['clear_identical'].items():
                assert data['endpoints'][t].items()>=z.items()
            out[key]=data
    return out


if __name__=='__main__':
    if not __debug__:raise ValueError('requires checks')
    print(json.dumps({m:report(m) for m in '37'},sort_keys=True))
