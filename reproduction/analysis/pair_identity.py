"""Verify ordered, anonymous grade blocks against an inventory regraded from the raw records."""
from hashlib import sha256
from pathlib import Path
import gzip,json,re

DIR='pair_identity'
DATA=Path(__file__).resolve().parents[1]/'data'/DIR


def fingerprint(value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(raw).hexdigest()


def identifiers(obj):
    key=obj['name']
    if key not in ('rktrain3','rktrain7','zxtrain3','zxtrains'):raise ValueError(key)
    rows=obj['examples']
    assert len(rows)==8*obj['groups']==1488
    flag='same_total' if key.startswith('rk') else 'same'
    out=[]
    for i,r in enumerate(rows):
        assert type(r[flag]) is bool
        label=(r['group'],r['display'],r['prompt'],r['slot'],r['annotated'],r[flag])
        g,u=divmod(i,8)
        assert (label[0],label[1],label[2])==(g,u//4,u%4)
        assert label[3] in (0,1) and label[4]==(label[1]^(label[2]//2)^(label[2]%2))
        out.append(label)
    assert [i for i in range(186) if out[i*8][5]]==[126,178]
    return out


def certificate(obj,cohort):
    assert re.fullmatch('[a-f0-9]{64}',cohort)
    labels=identifiers(obj)
    rows=obj['examples']
    return dict(name=obj['name'],cohort=cohort,order=fingerprint(labels),
                header=fingerprint({k:v for k,v in obj.items() if k!='examples'}),
                groups=[fingerprint(rows[j:j+8]) for j in range(0,len(rows),8)])


def verify(obj,folder=None):
    base=DATA if folder is None else folder/DIR
    path=base/(obj['name']+'.json.gz')
    ref=json.loads(gzip.decompress(path.read_bytes()))
    if certificate(obj,ref['cohort'])!=ref:
        raise ValueError('ordered grade blocks differ from the regraded record')
    return ref['cohort'],ref['order']

