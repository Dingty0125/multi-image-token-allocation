"""Question-blind orientations computed from pairs of anonymous page summaries."""
import base64,math,struct
from . import same_page_inputs as pages

FILE='page_only.json.gz'
N=768
BANDS={'ratio':(48,336),'one':(0,384)}
RULES=('position','variation','entropy','saliency')
FORMAT=struct.Struct('>768f')


def packed(values):
    ordered=sorted(values,reverse=True)
    assert len(ordered)==N and all(math.isfinite(v) and v>=0 for v in ordered)
    code=base64.b64encode(FORMAT.pack(*ordered)).decode('ascii')
    assert unpack(code)==ordered
    return code


def unpack(code):
    raw=base64.b64decode(code,validate=True)
    assert len(raw)==FORMAT.size and base64.b64encode(raw).decode('ascii')==code
    weights=list(FORMAT.unpack(raw))
    assert weights==sorted(weights,reverse=True)
    assert all(math.isfinite(v) and v>=0 for v in weights)
    assert abs(math.fsum(weights)/N-1)<3.e-5
    return weights


def normalized(weights):
    assert len(weights)>0 and all(math.isfinite(v) and v>=0 for v in weights)
    scale=math.fsum(weights)
    assert scale>0
    x=[v/scale for v in weights]
    assert abs(math.fsum(x)-1)<1e-13
    return x


def summarize(values,bands=BANDS):
    """Integrate the incremental saliency after sorting once in descending order."""
    p=normalized(values)
    assert p==sorted(p,reverse=True)
    assert all(0<=lo<hi<=len(p) for lo,hi in bands.values())
    entropy=-math.fsum(v*math.log(v) for v in p if v)
    assert 0<=entropy<=math.log(len(p))+1e-13
    return dict(entropy=entropy,**{k:math.fsum(p[lo:hi]) for k,(lo,hi) in bands.items()})


def pair(features,menu):
    """Return first-page choices, ties and raw differences. No questions or grades."""
    assert menu in BANDS and len(features)==2
    scores=[]
    for f in features:
        assert set(f)=={'axes','weights'}
        u,v=f['axes']
        assert type(u)==type(v)==int
        assert 0<=u<=255*671*896 and 0<=v<=255*672*895
        y=summarize(unpack(f['weights']))
        scores.append((u+v,y['entropy'],y[menu]))
    diff=[x-y for x,y in zip(*scores,strict=True)]
    # Position is a constant policy. Its score and tie statistics are undefined.
    return dict(position=dict(first=1),**{
        k:dict(first=int(v>=0),tie=int(v==0),gap=v)
        for k,v in zip(RULES[1:],diff,strict=True)})


def decisions(pairs):
    result=[]
    for x in pairs:
        assert len(x)==2
        d={t:pair(x,t) for t in BANDS}
        for name in RULES[:-1]:assert d['ratio'][name]==d['one'][name]
        result.append(d)
    assert len(result)==184
    return result


def read(root=pages.DATA):
    if not __debug__:raise RuntimeError('assertions required')
    z=pages.link.read(root/FILE)
    assert set(z)=={'version','pairs','parent'} and z['version']==1
    fixed=decisions(z['pairs'])
    ref=pages.read(root)
    assert pages.link.digest(ref)==z['parent']
    return ref,fixed
