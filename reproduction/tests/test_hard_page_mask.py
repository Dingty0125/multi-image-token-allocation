"""Independent byte-level tests of the matched-mask verifier."""
import unittest
from copy import deepcopy
import numpy as np
from rerun import hard_page_check as ctl


class MaskBytes(unittest.TestCase):
    def fixture(self):
        old=dict(metadata={"weights":[list(range(768))]*2})
        old["plan"]=ctl.masks(old["metadata"]["weights"])
        d,_,p,b=ctl.expected(old,False)
        time=3
        n=d["cut"]
        a=[dict(tokens=[2],gaps=[0.])]*18
        r=dict(answers=a,check=dict(layers=28,seq=n+time,steps=1,cut=n),
               pack=dict(full_len=1554+time),suffix=time)
        tail=np.broadcast_to(np.arange(82,85),(3,18,time))
        calls=[];masks=[]
        for start,positions in ((0,np.concatenate([p,tail],2)),(0,p),(n,tail)):
            q=positions.shape[-1]
            z=np.zeros((18,q,q+start),dtype=np.float32)
            for row in range(18):
                for j in range(q):
                    z[row,j,:n]=b[int(j+start>=n)][row]
                    z[row,j,j+start+1:]=-np.inf
            masks.append(z)
            calls.append(dict(before=start,width=q,mask=ctl.sha(z),position=ctl.sha(positions)))
        key="4"*64
        h=dict(checked=56,rows=18,matched=deepcopy(calls[1:]),first=key)
        v=dict(checked=56,tokens=[[2]]*18,gaps=[[0.]]*18,calls=calls,matched=deepcopy(calls[1:]),
               direct=key,split=key,fresh=deepcopy(h),reversed=deepcopy(h),
               drift=[dict(cos=1.,top=1.)]*18)
        self.assertEqual(ctl.verify_replay(r,v,False,p,b),7)
        return r,v,p,b,masks

    def test_negative_zero_changes_byte_evidence(self):
        r,v,p,b,items=self.fixture()
        z=items[1]
        before=z.copy()
        z[12,125,70]=np.float32(-0.)
        self.assertTrue(np.array_equal(before,z))
        self.assertNotEqual(ctl.sha(before),ctl.sha(z))
        for point in (v["calls"][1],v["matched"][0],v["fresh"]["matched"][0],v["reversed"]["matched"][0]):
            point["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,False,p,b)

    def test_interior_change(self):
        r,v,p,b,items=self.fixture()
        z=items[-1]
        self.assertTrue(np.isfinite(z[5,1,52]))
        z[5,1,52]+=.01
        v["reversed"]["matched"][-1]["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,False,p,b)
        for point in (v["calls"][-1],v["matched"][-1],v["fresh"]["matched"][-1]):
            point["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,False,p,b)


    def test_count_and_sums(self):
        from hard_page_design import layout, ROWS, TWINS, indices
        old=dict(metadata={"weights":[list(range(768))]*2})
        old["plan"]=ctl.masks(old["metadata"]["weights"])
        d,fp,p,(pre,post)=ctl.expected(old,False)
        self.assertEqual(d["twins"],len(TWINS))
        self.assertEqual((len(set(ROWS)),len(TWINS)),(15,11))
        q=layout(old["metadata"]["weights"])
        self.assertEqual(ctl.digest(q),fp)
        for slot,idx in ((0,(4,14,7,16,15,6,8,5)),(1,(4,12,1,10,11,2,0,3))):
            self.assertEqual(indices(slot),idx)
            for row,(n,a,z) in zip(idx,((192,192,192),(192,192,336),(192,192,384),
                                        (384,384,384),(336,192,336),(336,192,384),
                                        (336,336,336),(336,336,384)),strict=True):
                k=n if slot==0 else 384-n
                self.assertEqual(sum(i<768 for i in q[row]),k)
                for mat,val in ((pre,a),(post,z)):
                    v=val if slot==0 else 384-val
                    w=np.exp(mat[row].astype(float))
                    self.assertAlmostEqual(w[15:15+k].sum(),v,places=4)
                    self.assertAlmostEqual(w[17+k:-1].sum(),384-v,places=4)
                    self.assertTrue((w[:15]==1).all() and (w[15+k:17+k]==1).all() and w[-1]==1)
            self.assertFalse(pre[idx[3]].any() or post[idx[3]].any())
            self.assertTrue(np.array_equal(pre[idx[4]],pre[idx[5]]))
            self.assertTrue(np.array_equal(post[idx[5]],post[idx[7]]))
            self.assertFalse(np.array_equal(pre[idx[5]],pre[idx[7]]))
        self.assertTrue(np.array_equal(p[:,4],p[:,13]))
        for j,k in TWINS:self.assertTrue(np.array_equal(pre[j],pre[k]))
        for bad in (-1,2,True,0.5):
            with self.assertRaises(ValueError):indices(bad,7)
            with self.assertRaises(ValueError):indices(0,bad)

    def test_direction_and_exact_repeats(self):
        from hard_page_design import questions, stopped
        self.assertEqual(questions(["Q","q","Q","Q ","q"])[:2],([0,1,0,2,1],[0,1,3]))
        self.assertEqual(stopped([1]*31+[2],[1]*31+[0],[2]),(0,0,1))
        self.assertEqual(stopped([1]*32,[0]+[1]*31,[2]),(1,1,1))
        with self.assertRaises(AssertionError):stopped([2,3],[1,1],[2])
        with self.assertRaises(AssertionError):stopped([1],[1],[2])


if __name__=="__main__":unittest.main()
