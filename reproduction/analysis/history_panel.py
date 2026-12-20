"""Load anonymous within-request equality classes and match both historical runs."""
from pathlib import Path
import gzip,json
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'data'
FIELDS=('score','literal','cap','first','tie','length','text','amount','tokens','margin','gaps')
GRADES=('score','literal')
STAGES=('','I.','II.')
WIDTHS=(96,384)
BASIC=('U0','U1','V0','V1')
SITES=('U','V','copyU','copyV','rotateU','rotateV','altU','altV')
EXPOSE=tuple(tag+str(w) for stem in SITES for tag in ([stem,'hide'+stem] if stem in SITES[:4] else [stem]) for w in (0,1))
CACHE=tuple(tag+str(w) for tag in ('UU','UV','VU','VV','F') for w in (0,1))
TAGS=EXPOSE+CACHE
META=('group','display','prompt','slot','annotated','same_total')
N,G=1488,186


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def name(prefix,k,slot,tag):
    return f"{prefix}{k}.{0 if tag=='U0' else slot}.{tag}"


def layout():
    ans=[]
    for prefix in STAGES:
        for k in WIDTHS:
            for group in ((BASIC,) if prefix else (EXPOSE,CACHE)):
                for slot in (0,1):
                    ans.extend(name(prefix,k,slot,tag) for tag in group if tag!='U0' or not slot)
    assert len(TAGS)==34 and len(set(ans))==len(ans)==162
    return ans


def rowcheck(r,i,matrix,columns):
    g,h=divmod(i,8)
    display,j=divmod(h,4)
    assert all(type(r[t]) is int for t in META[:5]) and type(r['same_total']) is bool
    assert (r['group'],r['display'],r['prompt'])==(g,display,j)
    assert r['slot'] in (0,1) and r['annotated']==(display^(j//2)^(j%2))
    assert len(r['values'])==len(FIELDS)
    assert all(len(v)==162 and all(type(x) is int for x in v) for v in r['values'])
    binary={k:set(matrix[k][i]) for k in FIELDS[:5]}
    assert all(binary[k]<={0,1} for k in FIELDS[:4]) and binary['tie']<={-1,0,1}
    # Rejections also cover contradictory codes for equal records within the same answer set.
    codes={k:{} for k in ('text','amount','tokens','gaps','margin')}
    for index,key in enumerate(columns):
        score,literal,cap,first,tie,n,text,amount,tokens,margin,gaps=(x[index] for x in r['values'])
        simple=key.startswith('I.')
        assert (tie==-1)==(tokens==-1)==(gaps==-1)==simple
        assert 1<=n<=24 and (not cap or n==24)
        assert (not first or simple or tie==1) and literal<=score
        assert (amount!=-1 or not score)
        for field,val,condition in (
            ('text',text,(amount,literal)),('amount',amount,score),('margin',margin,first),
            ('tokens',tokens,(text,n,cap)),('gaps',gaps,(margin,tie,n))):
            if val==-1:
                assert field in ('amount','tokens','gaps')
                continue
            seen=codes[field]
            assert 0<=val<=len(seen) and seen.setdefault(val,condition)==condition


def previous(data,model,rows,columns,root):
    for prefix,folder,stem in [('I.','receipts','rktrain'),('II.','strength','skytrain')]:
        old=read(root/folder/(stem+model+'.json.gz'))
        assert old['groups']==G and old['name']==stem+model
        assert all(all(x[k]==y[k] for k in META) for x,y in zip(rows,old['examples'],strict=True))
        check={'score':'score','literal':'exact','cap':'cap','first':'tie'}
        if prefix=='II.':check['tie']='any_tie'
        a=[]
        b=[]
        for k,tag in zip(WIDTHS,('f1','n4'),strict=True):
            for slot in (0,1):
                for arm,action in zip('BMCO',BASIC,strict=True):
                    if slot and arm=='B':continue
                    a.append(columns.index(name(prefix,k,slot,action)))
                    if prefix=='I.':
                        pos=old['rates'].index(tag)*len(old['columns'])
                        b.append(pos+old['columns'].index(arm if arm=='B' else arm+str(slot)))
                    else:
                        label='B' if arm=='B' else arm+'14.'+str(slot)
                        b.append(old['columns'].index(tag+'.'+label))
        assert len(set(a))==len(set(b))==14
        for field in [*check,'fail']:
            values=(data['amount']==-1) if field=='fail' else data[field]
            words=[r[check.get(field,'fail')] for r in old['examples']]
            assert np.array_equal(values[:,a],np.asarray(words)[:,b]),(prefix,field)


class Panel:
    def __init__(self,model,root=DATA):
        model=str(model)
        assert model in ('3','7') and __debug__
        obj=read(root/'receipts'/('acctrain'+model+'.json.gz'))
        rows=obj['examples']
        columns=layout()
        self.model=model
        assert obj['name']=='acctrain'+model and obj['groups']==G and len(rows)==N
        assert obj['columns']==columns and obj['fields']==list(FIELDS)
        raw=np.array([r['values'] for r in rows],dtype=np.int64)
        assert raw.shape==(N,len(FIELDS),162)
        data=dict(zip(FIELDS,raw.transpose(1,0,2),strict=True))
        for i,r in enumerate(rows):rowcheck(r,i,data,columns)
        previous(data,model,rows,columns,root)
        self.meta={k:np.array([r[k] for r in rows]) for k in META}
        self.fields=data
        self.columns=columns
        self.loc={p:j for j,p in enumerate(columns)}
        self.slot=self.meta['slot']
        assert (self.slot!=self.meta['annotated']).sum()==16 and self.meta['same_total'].sum()==16
        self.rows=np.arange(N)
        self.memo={}

    def ids(self,k,tag,prefix='',opposite=False):
        assert k in WIDTHS and prefix in STAGES and tag in (BASIC if prefix else TAGS)
        key=(k,tag,prefix,opposite)
        if key not in self.memo:
            ids=np.array([self.loc[name(prefix,k,u,tag)] for u in (0,1)])
            self.memo[key]=ids[self.slot^int(opposite)]
        return self.memo[key]

    def get(self,field,k,tag,prefix='',opposite=False):
        ids=self.ids(k,tag,prefix,opposite)
        return self.fields[field][self.rows,ids]

    def flagged(self,k,tag,prefix='',opposite=False):
        f='first' if prefix=='I.' else 'tie'
        return (self.get(f,k,tag,prefix,opposite)|self.get('cap',k,tag,prefix,opposite)).astype(bool)

    def gain(self,grade,k,prefix='',opposite=False):
        return (1-self.get(grade,k,'U0',prefix,opposite))*self.get(grade,k,'V1',prefix,opposite)

    def membership(self,grade,prefix='',opposite=False):
        a,b=(self.gain(grade,k,prefix,opposite) for k in WIDTHS)
        return dict(all=np.ones(N,dtype=np.int64),low=a,high=b,both=a*b,low_only=a*(1-b),high_only=b*(1-a))

    def vector(self,grade,opposite=False):
        return {(k,a):self.get(grade,k,a,opposite=opposite) for k in WIDTHS for a in TAGS}
