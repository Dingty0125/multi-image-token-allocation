"""Exact arrival orders and shared physical emissions for the cached two-request experiment."""
import numpy as np
from .orientation import near

MENUS=('ratio','one')
CHOOSE=tuple(m+str(i) for m in MENUS for i in range(2))
IN_CACHE=CHOOSE+('b768',)
NEW=IN_CACHE+tuple(s+t for s in ('s','r') for t in CHOOSE)
OLD=CHOOSE+('b576','b768')
ACTIONS=NEW+tuple('o'+x for x in OLD)
LOC={k:i for i,k in enumerate(ACTIONS)}
GROUPS=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
TERMS=('Hc-Mc','Hc-Wc','Mc-Wc','Hc-Sc','Mc-Sc',
       'AH-Hc','AM-Mc','AH-AM','Hc-H0','Mc-M0','delta_partner',
       'H0-M0','H0-B0','M0-B0','delta_H','delta_M','Sc-S_old')
NAMES=tuple(m+'.'+k for m in MENUS for k in TERMS)+('Wc-W0',)
assert len(NAMES)==len(set(NAMES))==35 and len(LOC)==19


def ordered(menu,i,j,long,short,prior):
    """First request i, second request j. The consumer never sees j's text in advance."""
    def slot(x):return menu+str(x)
    def adaptive(v):
        front=slot(v[i])
        return front,(front if v[i]==v[j] else 'r'+slot(v[j]))
    own=(slot(short[i]),slot(short[j]))
    chosen=slot(long[i])
    return dict(c=(chosen,chosen),Wc=('b768',)*2,
                Sc=tuple('s'+x for x in own),A=adaptive(short),G=own,
                reuse=(own[0],own[0]),oldA=adaptive(prior),
                S_old=('s'+slot(prior[i]),'s'+slot(prior[j])),
                fresh=('o'+chosen,)*2,B0=('ob576',)*2,W0=('ob768',)*2,
                Short0=('o'+slot(prior[i]),'o'+slot(prior[j])))


def matrix(menu,long,short,prior):
    assert menu in MENUS and all(len(t)==4 and set(t)<={0,1} for t in (long,short,prior))
    tables=[]
    for pairs in GROUPS:
        out={}
        for a,b in pairs:
            for i,j in ((a,b),(b,a)):
                for name,arms in ordered(menu,i,j,long,short,prior).items():
                    if name not in out:out[name]=np.zeros((4,len(LOC)))
                    for k,arm in zip((i,j),arms,strict=True):
                        out[name][k,LOC[arm]]+=1/8
        for weights in out.values():near(weights.sum(1),.25)
        tables.append(out)
    levels={}
    for name in ('Wc','Sc','G','S_old','B0','W0','Short0'):
        a,b,c=[t[name] for t in tables]
        assert np.array_equal(a,b) and np.array_equal(b,c)
        levels[name]=a
    for name,fmt in [('c','{}c'),('fresh','{}0'),('A','A{}'),('reuse','reuse{}'),('oldA','oldA{}')]:
        a,b,c=[t[name] for t in tables]
        for label,v in [('H',a),('M1',b),('M2',c),('M',(b+c)/2)]:
            levels[fmt.format(label)]=v
    # Verify the independent donor identity and the two-order fallback identity per physical call.
    codes=lambda i:LOC[menu+str(long[i])]
    own=np.zeros_like(levels['G'])
    same=own.copy()
    different=own.copy()
    for i in range(4):
        own[i,codes(i)]+=.25
        same[i,codes(i^1)]+=.25
        for j in (i^2,i^3):different[i,codes(j)]+=.125
    near(levels['Hc'],(own+same)/2)
    near(levels['Mc'],(own+different)/2)
    near(levels['Hc']-levels['Mc'],(same-different)/2)
    levels.update(own=own,same=same,opposite=different)
    stats={}
    for label,ch in [('A',short),('oldA',prior)]:
        agree=[]
        for name,pairs in zip(('H','M1','M2'),GROUPS,strict=True):
            v=np.zeros_like(own)
            agree.append(sum(ch[a]==ch[b] for a,b in pairs)/2)
            for a,b in pairs:
                for i in (a,b):
                    k=menu+str(ch[i])
                    v[i,LOC[k]]+=.25
                    if ch[a]!=ch[b]:
                        v[i,LOC['r'+k]]+=.125
                        v[i,LOC[k]]-=.125
            near(v,levels[label+name])
        stats[label]=dict(H=agree[0],M1=agree[1],M2=agree[2],M=sum(agree[1:])/2)
    for name,pairs in zip(('H','M1','M2'),GROUPS,strict=True):
        stats.setdefault('branch_flip',{})[name]=sum(
            (short[a]==short[b])!=(prior[a]==prior[b]) for a,b in pairs)/2
    flips=stats['branch_flip']
    flips['M']=(flips['M1']+flips['M2'])/2
    return levels,stats


def differences(v):
    result={}
    for term in TERMS:
        if term=='delta_partner':t=(v['Hc']-v['Mc'])-(v['H0']-v['M0'])
        elif term in ('delta_H','delta_M'):
            u=term[-1]
            t=(v[u+'c']-v['Wc'])-(v[u+'0']-v['B0'])
            near(t,(v[u+'c']-v[u+'0'])-(v['Wc']-v['W0'])-(v['W0']-v['B0']))
            near(v[u+'0']-v['W0'],(v[u+'c']-v['Wc'])-(v[u+'c']-v[u+'0'])+(v['Wc']-v['W0']))
        else:
            left,right=term.split('-')
            t=v[left]-v[right]
        result[term]=t
    return result


def bounds(net,boxes):
    """One interval per actual call, even if multiple policies request it."""
    assert net.shape==(35,4,19) and boxes.shape==(4,19,4,5)
    near(net.sum((1,2)),0.)
    pos=np.maximum(net,0)
    neg=np.minimum(net,0)
    z=np.einsum('lij,ijgb->lgb',pos,boxes)+np.einsum('lij,ijgb->lgb',neg,boxes[:,:,:,[0,2,1,4,3]])
    near(z[:,:,0],np.einsum('lij,ijg->lg',net,boxes[:,:,:,0]))
    assert np.min(np.diff(z[:,:,[3,1,0,2,4]],axis=2))>=-1.e-12
    return z


def cost(levels,stats,sel,text,length):
    """Expected positions per two-question session. Reuse removes one 18-token reader header."""
    assert len(sel)==len(text)==4 and min(sel)>78 and min(text)>18 and length.shape==(4,19)
    avg=sum(sel)/4
    common=sum(text)/2
    rows={}
    def record(name,vid,reader,selector,header,expect):
        assert vid+reader==expect
        generation=float(np.sum(2*levels[name]*length))
        rows[name]=dict(visual=expect,preview=vid,reader=reader,selector_text=selector,
                        reader_text=common-18*header,generated=generation,decode=generation-2)
    record('Wc',0,768,0,1,768)
    record('W0',0,1536,0,0,1536)
    record('B0',0,1152,0,0,1152)
    record('Sc',192,576,2*avg-78,0,768)
    record('Short0',384,768,2*avg,0,1152)
    for name in ('H','M'):
        p=stats['A'][name]
        record(name+'0',384,768,avg,0,1152)
        record(name+'c',384,384,avg,1,768)
        record('A'+name,192,384+192*(1-p),2*avg-78,p,768-192*p)
        record('reuse'+name,192,384,avg,1,576)
        rows['A'+name].update(agree=p,fallback=1-p,old_agree=stats['oldA'][name],
                              branch_flip=stats['branch_flip'][name],saving=192*p,
                              possible_Sc_saving=288*p,old_visual=768-192*stats['oldA'][name])
    return rows

