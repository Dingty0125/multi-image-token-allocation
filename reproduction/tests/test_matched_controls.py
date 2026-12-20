import unittest
from itertools import product
import numpy as np
from analysis import matched_controls as c


class Matched(unittest.TestCase):
    def test_all_three_choice_regradings(self):
        rows=np.array(list(product((0,1,2),repeat=6)))
        x=rows%2
        cases=c.compare(x[:,0],x[:,1],x[:,2:4],x[:,4:],rows==2,True)
        for i,row in enumerate(rows):
            v=[]
            for b,o,m,m1,z,z1 in product(*[(0,1) if q==2 else (q,) for q in row]):
                gain=bool(o and not b)
                v.append(dict(gain=gain,M=gain and m and not(z or z1),C=gain and z and not(m or m1),
                    best_M=gain and (m or m1) and not(z or z1),best_C=gain and (z or z1) and not(m or m1),
                    both=gain and (m or m1) and (z or z1),neither=gain and not(m or m1 or z or z1)))
            self.assertEqual({k:bool(t[i]) for k,t in cases.items()},{k:all(a[k] for a in v) for k in v[0]})

    def test_all_nine_opponents(self):
        for k in c.strength.LEVELS:
            for d in (0,1):
                ids=c.columns(k,d,9)
                assert ids[:3]==[k+'.B',k+'.O14.'+str(d),k+'.M14.'+str(d)]
                self.assertEqual(ids[10],k+'.C14.'+str(d))
                for n in (2,3,9):
                    self.assertEqual(len(c.columns(k,d,n)),2*n)
                    self.assertTrue(set(c.columns(k,d,n))<=set(ids)<=set(c.strength.columns()))
        y=np.zeros((1,18),int)
        y[0,1]=y[0,2]=1
        for j in range(18):
            flags=np.zeros_like(y)
            flags[0,j]=1
            args=y[:,0],y[:,1],y[:,2:10],y[:,10:],flags
            self.assertTrue(c.compare(*args,False)['M'][0])
            self.assertEqual(c.compare(*args,True)['M'][0],3<=j<10)
            if j>=10:
                y[0,j]=1
                self.assertFalse(c.compare(*args,False)['M'][0])
                y[0,j]=0

    def test_both_directions(self):
        x=np.array([[0,1,0,1],[0,1,1,0],[1,1,0,1]])
        swap=x[:,[0,1,3,2]]
        def go(y):return c.compare(y[:,0],y[:,1],y[:,2:3],y[:,3:],np.zeros_like(y),True)
        a=c.switches(go(x),go(swap))
        self.assertEqual(a['forward'].tolist(),[True,False,False])
        self.assertEqual(a['backward'].tolist(),[False,True,False])
        self.assertEqual(a['double'].tolist(),[True,True,False])
