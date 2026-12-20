"""Paired counterfactuals for both directions. No cue, preview choice or label is supplied."""
from fraction_design import schedule


def layout(n,permuted=False):
    assert n in (384,768)
    paths=[]
    ends=[('L',n//4),('H',n)]
    def action(name,k,arm,d=0,source=None,feed=None):
        plan=schedule(n,k)
        idx=plan['lookup']['fixed'][d][arm]
        mask,a,b=plan['outputs'][idx]
        paths.append(dict(name=name,arm=arm,k=k,mask=mask,m=[a,b],
                          reference=source or name,feed=feed or name))
    for tag,k in ends:
        action(tag+'B',k,'B')
        for d in (0,1):
            for arm in 'MCO':
                action(tag+arm+str(d),k,arm,d)
    for s,length in ends:
        for tag,k in ends:
            for d in (0,1):
                for arm in 'MC':
                    name=tag+arm+str(d)+'_'+s
                    action(name,k,arm,d,source='R'+name)
                    action('R'+name,length,'B',feed=name)
        name='I'+s
        action(name,length,'B',source='R'+name)
        action('R'+name,length,'B',feed=name)
    if permuted:
        paths=[paths[(i*17+7)%len(paths)] for i in range(len(paths))]
    assert len(paths)==len({row['name'] for row in paths})==50
    ids={row['name']:i for i,row in enumerate(paths)}
    src=[ids[row['reference']] for row in paths]
    feed=[ids[row['feed']] for row in paths]
    for i,r in enumerate(paths):
        assert feed[feed[i]]==feed[i] and src[src[i]]==src[i]
        if src[i]!=i:
            assert feed[src[i]]==i==feed[i] and paths[src[i]]['arm']=='B'
        if feed[i]!=i:
            assert src[feed[i]]==i==src[i] and r['arm']=='B'
        assert sum(r['m'])==n
    return dict(rows=paths,ids=ids,source=src,feed=feed)


def ordinary(k):
    return [k+'B']+[k+arm+d for d in '01' for arm in 'MCO']


def report_keys():
    return (ordinary('L')+ordinary('H')+
            [k+a+d+'_'+r for r in 'LH' for k in 'LH' for d in '01' for a in 'MC']+['IL','IH'])

