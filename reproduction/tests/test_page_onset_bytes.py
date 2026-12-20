"""Independent byte-level tests of the matched-mask verifier."""
import unittest
from copy import deepcopy
import numpy as np
from rerun import page_onset_check as ctl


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
                    if row<9 or j+start>=n:z[row,j,:n]=b[row]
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


if __name__=="__main__":unittest.main()
