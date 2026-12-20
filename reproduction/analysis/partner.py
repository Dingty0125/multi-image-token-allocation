"""Summarize same-slot, duplicate-slot and separate versus joint feature comparisons."""
from pathlib import Path
import json,gzip,math

DATA=Path(__file__).resolve().parents[1]/'data'/'partner'
MODES=('partner','slots','layout')
KEYS=('dupsm3','duptrain3')
SITES,DIM=384,2048


def check(u):
    assert set(u)=={'same','changed','sites','max_abs','min_cos'}
    n,h,d,c=[u[k] for k in ('changed','sites','max_abs','min_cos')]
    assert type(n)==type(h)==int and 0<=h<=SITES and h<=n<=h*DIM
    assert u['same'] is (n==0) and type(c)==type(d)==float
    assert math.isfinite(d) and math.isfinite(c)
    assert d>=0 and -1.0000000001<=c<=1.0000000001
    if u['same']:assert d==0
    if d==0:assert abs(c-1)<1.e-10  # Permit signed-zero changes.


def validate(z):
    assert set(z)=={'key','pairs','sites','dimension','observations'}
    assert z['key'] in KEYS and z['pairs']==(1 if z['key']==KEYS[0] else 186)
    assert z['dimension']==DIM and z['sites']==SITES
    assert len(z['observations'])==2*z['pairs']
    for i,r in enumerate(z['observations']):
        assert set(r)=={'pair','slot',*MODES} and (r['pair'],r['slot'])==divmod(i,2)
        for k in MODES:check(r[k])
    return z


def report(z):
    rows=validate(z)['observations']
    n=len(rows)
    out=dict(key=z['key'],pairs=z['pairs'],images=n,sites=n*SITES,elements=n*SITES*DIM)
    for k in MODES:
        changed=[r for r in rows if not r[k]['same']]
        out[k]=dict(images=len(changed),pairs=len({r['pair'] for r in changed}),
                    sites=sum(r[k]['sites'] for r in rows),elements=sum(r[k]['changed'] for r in rows),
                    max_abs=max(r[k]['max_abs'] for r in rows),min_cos=min(r[k]['min_cos'] for r in rows))
    return out


def read(path):
    z=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==z['key']+'.json.gz'
    return z


if __name__=='__main__':
    for key in KEYS:
        print(json.dumps(report(read(DATA/(key+'.json.gz'))),indent=2,allow_nan=False))

