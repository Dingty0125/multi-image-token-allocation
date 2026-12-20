"""Equal-price selection. Use independent rate indices and check arbitrary grades."""
from itertools import product
import unittest
import random
try:
    import numpy as np
    from analysis import preview_width as p
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    np=None


def row(a,b,group=0):
    return dict(group=group,annotated=1,small=a,large=b,st=0,lt=0,extra_text=130)


def arms(i,a,b):
    labels={'B':7*(i-1),'S':7*(i-2)+5+a}
    if i>2:
        labels['L']=7*(i-3)+5+b
        labels['I']=7*(i-3)+5+a
    return labels


def record(v,b,group=0):
    return dict(annotated=1,slot=b,group=group,score=v,exact=[int(x==1) for x in v],
                tie=[0]*49,cap=[0]*49)


@unittest.skipIf(np is None,'numpy')
class PreviewTest(unittest.TestCase):
    def test_prices(self):
        for a,b in product(range(2),repeat=2):
            v=[i/48 for i in range(49)]
            z=record(v,b)
            ans=p.comparisons(row(a,b),z,'score')
            self.assertEqual(len(ans),11)
            for tag,(est,lo,hi,x,y) in ans.items():
                total,names=tag.split('.')
                u,w=[arms(int(total)//192,a,b)[k] for k in names]
                self.assertEqual((x,y),(v[u],v[w]))
                self.assertEqual((est,lo,hi),(v[u]-v[w],)*3)
                self.assertEqual(192*(u//7+1)+(0 if names[0]=='B' else 384 if names[0]=='L' else 192),
                                 int(total)-(192 if names[0]=='I' else 0))
                self.assertEqual(192*(w//7+1)+(0 if names[1]=='B' else 384 if names[1]=='L' else 192),
                                 int(total)-(192 if names[1]=='I' else 0))

    def test_tied_or_truncated(self):
        rng=random.Random(261221)
        for a,b in product(range(2),repeat=2):
            v=[rng.random() for _ in range(49)]
            for j in range(32):
                z=record(v,b)
                for i in range(28):z[rng.choice(['tie','cap'])][i]=rng.randrange(2)
                obs=p.comparisons(row(a,b),z,'score')
                for label,(est,lo,hi,x,y) in obs.items():
                    n,k=label.split('.')
                    u,w=[arms(int(n)//192,a,b)[t] for t in k]
                    changed=sorted({h for h in (u,w) if z['tie'][h] or z['cap'][h]})
                    possible=[]
                    for vals in product([0,1],repeat=len(changed)):
                        copy=list(v)
                        for h,val in zip(changed,vals):copy[h]=val
                        possible.append(copy[u]-copy[w])
                    self.assertEqual((lo,hi),(min(possible),max(possible)))

    def test_unequal_groups(self):
        d=[row(1,0),row(1,0),row(0,1,1)]
        values=[record([float(i%2) for i in range(49)],v['large'],v['group']) for v in d]
        data={k:dict(name='kdeval'+k,dataset='mp',groups=2,examples=values) for k in '37'}
        headers,x,details,agg=p.build(d,data,'exact')
        self.assertEqual(x.shape,(2,25))
        self.assertEqual(list(x[:,0]),[1,-1])
        self.assertEqual(agg['average'],[.5,.5])
        self.assertEqual(agg['correct'],[2,1])
        self.assertEqual(agg['changed'],3)
        self.assertEqual(len(details),22)
        self.assertEqual(headers[3],'3.384.SB')
        self.assertTrue(np.array_equal(x[:,3:14],x[:,14:]))
        d[-1]['annotated']=0
        with self.assertRaises(AssertionError):p.build(d,data,'exact')


if __name__=='__main__':unittest.main()
