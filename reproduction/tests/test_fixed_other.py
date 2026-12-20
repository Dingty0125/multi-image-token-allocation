"""Catch changes in the unexpanded image, mis-specified weights and incorrect shared-key bounds."""
import unittest
import copy
try:
    import numpy as np
    from analysis.fixed_other import panel
    from rerun.fixed_other import gallery, specs
    from fraction_design import schedule,widths
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def fake(n):
    def row(total,d):
        k=total//2 if d==0 else total*7//8 if d==1 else total//8
        return list(range(k))+list(range(n,n+total-k))
    def level(k):
        return dict(k=k,ids=[row(k,d) for d in range(3)],answers=[dict(
            key=0,pack=[1,2],prompt_sha=2,user_sha=1,outputs=['ans']*(7 if k==n else 14))])
    cfg=dict(model='7b',n=n,smoke=False,settings=[schedule(n,k) for k in widths(n)])
    return cfg,dict(levels=[level(k) for k in widths(n)])


@unittest.skipIf(np is None,'NumPy unavailable')
class FixedOther(unittest.TestCase):
    def test_nesting(self):
        for n in (384,768):
            cfg,g=fake(n)
            self.assertEqual(specs(cfg),n)
            self.assertEqual(gallery(g,n),1)
            bad=copy.deepcopy(cfg)
            bad['settings'][0]['lookup']['fixed'][0]['B']=0
            with self.assertRaises(AssertionError):specs(bad)
            for direction in (1,2):
                changed=copy.deepcopy(g)
                ids=changed['levels'][-1]['ids'][direction]
                ids[-1 if direction==1 else n//8-1]+=1
                with self.assertRaises(AssertionError):gallery(changed,n)
            g['levels'][0]['answers'][0]['pack'][0]=3
            with self.assertRaises(AssertionError):gallery(g,n)

    def test_shared_b(self):
        v=[0]*49
        bad=[0]*49
        bad[28]=1
        v[24]=1
        cases=[dict(slot=d,group=d,score=v,tie=bad,cap=[0]*49) for d in (0,1)]
        out=panel(dict(examples=cases,groups=2),'score')
        self.assertEqual(out.shape,(2,5,3))
        np.testing.assert_array_equal(out[0,4],[1,1,1])
        np.testing.assert_array_equal(out[1,4],[-1,-1,-1])
        np.testing.assert_array_equal(out[0,0],[0,1,1])
        np.testing.assert_array_equal(out[0,2],[-1,-1,0])


if __name__=='__main__':
    unittest.main()
