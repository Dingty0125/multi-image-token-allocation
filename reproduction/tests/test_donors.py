import hashlib
from itertools import product
from random import Random
import unittest

try:
    import numpy as np
    from analysis import donors as a
    from rerun.donors import coding
    from donor_design import transfers,rules,assign
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    a=None


def toy(n,seed=173):
    g=Random(seed)
    rows=[]
    for i in range(n):
        values=[g.choice((0,0,1,2,4,8)) for _ in range(28)]
        tied=[0]*28
        tied[g.randrange(28)]=1
        group=i//16
        tab={'score':[0,1,2,3],'exact':[0,1,2,3]}
        rows.append(dict(pair=i//8,block=group,display=(i//4)%2,prompt=i%4,slot=g.randrange(2),
                         annotated=((i//4)^(i//2)^i)&1,score=values,exact=values,cap=[0]*28,
                         tie=tied,first=[0]*28,invalid=[0]*28,equivalent=tab,
                         drift={k:[0]*4 for k in ['text','score','exact']}))
    return rows


def raw(z):
    def one(j):
        return int(z[j]==8)-int(z[j]==4)
    result=[]
    for j in (2,6,10):
        c=one(j+2)-one(j)
        w=one(j+3)-one(j+1)
        result.extend((c/2,w/2,(c-w)/2))
    result.extend(result[i+3]-result[i] for i in range(3))
    return np.array(result)


@unittest.skipIf(a is None,'Requires NumPy')
class DonorControls(unittest.TestCase):
    def test_assignment(self):
        def identity(x):return hashlib.sha256(str(x).encode()).hexdigest()
        ids=[[identity(2*i),identity(2*i+1)] for i in range(186)]
        groups=assign(ids)
        self.assertEqual(groups,assign([row[::-1] for row in ids]))
        self.assertEqual(len(groups),93)
        self.assertEqual(sorted(sum(groups,[])),list(range(186)))
        with self.assertRaises(AssertionError):assign(ids[:-1])
        with self.assertRaises(AssertionError):assign([ids[0],ids[0]])

    def test_map(self):
        g=Random(1231)
        scores=[[g.randrange(50) for _ in range(384)] for _ in range(4)]
        rank=[list(np.argsort(-np.array(z),kind='stable')) for z in scores]
        items=transfers(scores[:2],scores[2:])
        self.assertEqual(rules()['anchors'],list(range(1,28,2)))
        for i,row in enumerate(items):
            d,kind=divmod(i,7)
            q=1-d
            head=sorted([q*384+v for v in rank[q][:12]])
            added=sorted([q*384+v for v in rank[q][12:48]])
            untouched=[d*384+v for v in rank[d][:336]]
            self.assertEqual(row['keep'],sorted(untouched+head+added))
            diff={k:t for k,t in zip(row['keep'],row['source']) if k!=t}
            part=[[],head,head,added,added,head+added,head+added][kind]
            self.assertEqual(sorted(diff),sorted(part))
            if kind:
                origin=2+(kind-1)%2
                for index,slc in [(head,slice(None,12)),(added,slice(12,48))]:
                    if index[0] in diff:
                        self.assertEqual([diff[x] for x in index],[384*origin+v for v in sorted(rank[origin][slc])])

    def test_scoring(self):
        self.assertEqual(coding(['a','b','a','c'],['A','B','C','D'],str.lower),([0,1,0,3],[5,2,8,0]))
        h={'A':4,'B':8,'X':0}
        vals=[]
        r=toy(1)[0];r['slot']=0
        for p,q in product('ABX',repeat=2):
            r['score'][6]=h[p]
            r['score'][8]=h[q]
            vals.append(a.transition([r],'score','added','C')['tracking'])
        self.assertEqual(vals,[0,1,.5,-1,0,-.5,-.5,.5,0])

    def test_matrices(self):
        rows=toy(1488)
        data=a.validate(dict(groups=93,columns=a.COLUMNS,dataset='cord',partition='train',name='dntrain3',examples=rows))
        observed=a.paired(rows,'score')
        direct=np.stack([raw(r['score'][r['slot']*14:(r['slot']+1)*14]) for r in rows])
        np.testing.assert_array_equal(observed,direct.reshape(93,16,12).mean(1))
        y=a.report(data,False)['score']
        for j,k in enumerate(a.plan()):
            self.assertAlmostEqual(y['scores'][k]['est'],direct.mean(0)[j])
            self.assertEqual(y['scores'][k]['zero'],sum(observed[:,j]==0))

    def test_across_flags_and_directions(self):
        rows=toy(5)
        rows[0]['slot']=1-rows[0]['annotated']
        for r in rows[1:]:r['slot']=r['annotated']
        bounds=a.uncertainty(rows,'score')
        labels=np.array([r['annotated'] for r in rows])
        obs=tuple(r['slot'] for r in rows)
        trial={'directions':[],'both':[],'flags':[]}
        for route in product((0,1),repeat=len(rows)):
            if sum(labels!=route)>1:continue
            vv=[]
            for r,d in zip(rows,route):
                v=r['score'][d*14:(d+1)*14]
                idx=r['tie'].index(1)-14*d
                options=[raw(v)]
                if 0<=idx<14:
                    options.extend([raw(v[:idx]+[u]+v[idx+1:]) for u in (0,4,8)])
                vv.append(options)
            trial['directions'].append(np.mean([x[0] for x in vv],0))
            for z in product(*vv):
                trial['both'].append(np.mean(z,0))
                if route==obs:trial['flags'].append(np.mean(z,0))
        for j,k in enumerate(a.plan()):
            for name,values in trial.items():
                self.assertEqual(bounds[k][name],[np.min(values,axis=0)[j],np.max(values,axis=0)[j]])

    def test_constant_positive(self):
        rows=toy(1488)
        for r in rows:
            for start in [0,14]:
                r['score'][start+6]=4
                r['score'][start+8]=8
        z=a.infer(rows,'score')
        self.assertEqual(z['scores']['added.C']['est'],1.)
        self.assertFalse(z['joint'])
        self.assertIsNone(z['symmetry']['p']['added.C'])
        self.assertIsNone(z['symmetry']['holm']['added.C'])
        self.assertEqual(len(z['symmetry']['holm']),12)

    def test_detailed_transitions(self):
        rows=toy(2)
        for r in rows:
            r['slot']=r['annotated']=0
            r['prompt']=0
            r['score'][0]=r['score'][1]=1
            r['exact']=[0]*28
            r['score'][6]=0
            r['score'][8]=8
        rows[1]['invalid'][6]=1
        parsed=a.breakdown(rows,'score')['original_both_correct_clean']
        literal=a.breakdown(rows,'exact')['original_both_correct_clean']
        self.assertEqual(parsed['n'],2)
        self.assertEqual(literal['n'],2)
        details=parsed['tracking']['added.C']['paired_outputs']
        self.assertEqual([v['invalid_A'] for v in details],[0,1])
        self.assertEqual(sum(x['requests'] for x in details),2)

    def test_reverse_gap_drift_is_recorded(self):
        from copy import deepcopy
        from rerun.donors import verify_answer
        uid=[1,2,3]
        q='which'
        def digest(t):return hashlib.sha256(t.encode()).hexdigest()
        action=dict(tokens=[10,11],gaps=[.25,.5],margin=.25,pred='u',generated=2,capped=False)
        vals=[deepcopy(action) for i in range(28)]
        check=dict(layers=36,verified=72,cut=402,seq=421,hooks=72,steps=2,active=[[336,48]]*14+[[48,336]]*14)
        reverse=dict(answers=deepcopy(vals),check={**check,'active':check['active'][::-1]})
        reverse['answers'][27]['gaps'][1]=.625
        anchors=dict(reverse=reverse,reverse_max_abs=[0.]*28,direct=[action]*14,cos=[1.]*14,top=[True]*14)
        ans=dict(outputs=vals,prompt_sha=digest(q),user_sha=digest(str(uid)),compact_pos=digest('pos'),
                 pack=dict(full_len=805),check=check,anchors=anchors)
        smoke=dict(smoke=True,eos=[11],model='3b')
        watch=dict(pack=ans['pack'],user=uid)
        verify_answer(smoke,ans,q,watch,1)
        self.assertEqual(ans['outputs'][0]['gaps'][1],.5)
        self.assertEqual(anchors['reverse']['answers'][27]['gaps'][1],.625)
        reverse['answers'][27]['gaps'][1]=float('nan')
        with self.assertRaises(AssertionError):verify_answer(smoke,ans,q,watch,1)

    def test_collisions_and_constants(self):
        rows=toy(1488)
        for r in rows:
            r['equivalent']['score']=[0,1,2,2]
            r['score']=[12]*28
        out=a.infer(rows,'score',False)
        self.assertFalse(out['joint'])
        self.assertTrue(all(v['bounds']['both']==[0.,0.] for v in out['scores'].values()))
        self.assertEqual(a.breakdown(rows,'score')['distinct']['n'],0)
