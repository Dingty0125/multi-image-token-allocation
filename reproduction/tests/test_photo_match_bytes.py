"""Independent byte-level tests of the matched-mask verifier."""
import unittest
from copy import deepcopy
import numpy as np
try:
    from rerun import photo_match_check as ctl
except ImportError:
    from pilots import photo_match_check as ctl
from photo_match_design import ROWS,recipe,prompts,layout,preview_masks,orders


class MaskBytes(unittest.TestCase):
    def fixture(self):
        d,_,p,b=ctl.expected([list(range(384))]*2)
        time=3
        n=d["cut"]
        a=[dict(tokens=[2],gaps=[0.])]*18
        r=dict(answers=a,check=dict(layers=28,seq=n+time,steps=1,cut=n),
               pack=dict(full_len=786+time),suffix=time)
        tail=np.broadcast_to(np.arange(66,69),(3,18,time))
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
        r["trail"]=deepcopy(calls[1:])
        self.assertEqual(ctl.verify_replay(r,v,p,b),7)
        return r,v,p,b,masks

    def test_negative_zero_changes_byte_evidence(self):
        r,v,p,b,items=self.fixture()
        z=items[1]
        before=z.copy()
        z[12,125,70]=np.float32(-0.)
        self.assertTrue(np.array_equal(before,z))
        self.assertNotEqual(ctl.sha(before),ctl.sha(z))
        for point in (v["calls"][1],v["matched"][0],v["fresh"]["matched"][0],v["reversed"]["matched"][0],r["trail"][0]):
            point["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,p,b)

    def test_interior_change(self):
        r,v,p,b,items=self.fixture()
        z=items[-1]
        self.assertTrue(np.isfinite(z[5,1,52]))
        z[5,1,52]+=.01
        v["reversed"]["matched"][-1]["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,p,b)
        for point in (v["calls"][-1],v["matched"][-1],v["fresh"]["matched"][-1],r["trail"][-1]):
            point["mask"]=ctl.sha(z)
        with self.assertRaises(AssertionError):ctl.verify_replay(r,v,p,b)



class Photographs(unittest.TestCase):
    def test_owner_and_reference(self):
        for owner in (0,1):
            pair=[dict(q="Is the door open?") for _ in range(2)]
            pair[owner]["query"]="bicycle"
            a,b=prompts(pair)
            self.assertTrue(a.startswith("Use the photo with a bicycle."))
            self.assertEqual(b,a.replace("with ","without "))
            for f in (0,1):
                self.assertEqual([ctl.target(pair,j,f) for j in range(2)],[owner^f,1^owner^f])

    def test_tied_detector(self):
        self.assertEqual([ctl.direction([2.,2.],n) for n in (0,1)],[0,0])
        self.assertEqual([ctl.direction([2.,3.],n) for n in (0,1)],[1,0])
        with self.assertRaises(AssertionError):
            ctl.check_signal(dict(visual=96,extra_text=60,yes_no=[[3,1],[7,2]],scores=[2.,6.],rank=[1,0]))

    def test_preview_can_change_only_the_chosen_row(self):
        a=[0.]*384
        k,v=preview_masks([a,a])
        self.assertEqual(k,list(range(48)))
        self.assertEqual(v,list(range(384,432)))
        masks=layout([a,a])
        self.assertEqual(len(masks),18)
        for row,(_,w,s) in zip(masks,ROWS):
            self.assertEqual(row,list(range(w))+list(range(384,384+288-w)))
        exchange=list(range(9,18))+list(range(9))
        for pre in (True,False):
            values=recipe(exchange,pre)
            for i,(_,first,second) in enumerate(values):
                self.assertEqual(288,first+second)
                if pre and i<9:self.assertEqual(first,ROWS[i][1])
                else:self.assertEqual(first,ROWS[i][2])

    def test_end(self):
        for length in (1,24):
            y=[1.]*length
            self.assertEqual(ctl.stopped([5]*(length-1)+[0],y,[0]),(0,0,0))
        self.assertEqual(ctl.stopped([5]*24,[1.]*23+[0.],[0]),(1,0,1))
        with self.assertRaises(AssertionError):ctl.stopped([0,2],[0.,0.],[0])

    def test_empty_votes(self):
        answers=[dict(pred=v,generated=1,capped=False,margin=2,gaps=[2]) for v in ("?","","YES","None")]
        x=ctl.grades(answers,{"label":"yes","answers":["yes"]*6+["None","", " ", "?"]})
        self.assertEqual(x["score"],[0,0,1,0])
        self.assertEqual(x["votes"],[0,0,6,1])

    def test_new_positions(self):
        p=ctl.positions(812)
        self.assertEqual(list(p[:,14]),[14,14,14])
        self.assertEqual(list(p[:,398]),[15,30,38])
        self.assertEqual(list(p[:,401]),[41,41,41])
        self.assertEqual(list(p[:,784]),[41,56,64])
        self.assertEqual(list(p[:,785]),[65,65,65])
        self.assertEqual(list(p[:,-1]),[91,91,91])


if __name__=="__main__":unittest.main()
