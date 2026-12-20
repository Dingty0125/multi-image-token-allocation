"""Independent byte-level tests of the three-factor verifier."""
import unittest
from copy import deepcopy
import numpy as np
try:
    from rerun import factor_check as ctl
except ImportError:
    from pilots import factor_check as ctl
from factor_design import ROWS,recipe,prompts,layout,preview_masks,orders,TWINS,selected
from photo_match_design import prompts as render


class MaskBytes(unittest.TestCase):
    def test_preview_subtraction(self):
        r=dict(visual=96,extra_text=2,yes_no=[[16.,2**-22],[16.,0.]],scores=[16.,16.],rank=[0,1])
        self.assertEqual(ctl.check_signal(r),[16.,16.])
        r["scores"][0]=16.-2**-22
        with self.assertRaises(AssertionError):ctl.check_signal(r)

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
                    z[row,j,:n]=b[int(j+start>=n)][row]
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
            pair=[dict(q="Is the door open?",query=k) for k in ("bicycle","cat")][::1-2*owner]
            raw=render(pair)
            out=prompts(dict(prompts=[raw[i] for i in ([2,3,0,1] if owner else [0,1,2,3])]))
            self.assertTrue(out[0].startswith("Use the photo with a bicycle."))
            self.assertEqual(out[1],out[0].replace("with ","without "))
            with self.assertRaises(AssertionError):prompts(dict(prompts=out[::-1]))

    def test_rendered_names(self):
        raw=[dict(q="Is the door open?",query=k) for k in ("tie","cat")]
        ref=dict(ref=raw,positions=[2,3,0,1],slots=[[1,0,0,1],[0,1,1,0]])
        for j,t in enumerate(ref["positions"]):
            p=render(raw)[t]
            if t<2:self.assertIn("necktie.",p)
            for f in (0,1):
                self.assertEqual(ctl.cue_side(p,ref,j,f),ref["slots"][f][j])
        with self.assertRaises(AssertionError):ctl.cue_side(render(raw)[0],ref,0,0)

    def test_selected_rows(self):
        self.assertEqual(len(set(ROWS)),15)
        self.assertEqual(len({r[:2] for r in ROWS}),7)
        self.assertEqual(len(TWINS),11)
        for i,j in TWINS:self.assertEqual(ROWS[i][:2],ROWS[j][:2])
        for slot,ix in ((0,(4,14,2,5,7,15,16,8)),(1,(4,12,6,3,1,11,10,0))):
            self.assertEqual(selected(slot),ix)
            for num,r in enumerate(ix):
                signs=[(w if not slot else 288-w) for w in ROWS[r]]
                self.assertEqual(signs,[144+108*int(k) for k in format(num,"03b")])
        with self.assertRaises(ValueError):selected(True)
        with self.assertRaises(ValueError):selected(2)

    def test_prefix_only_and_reset(self):
        d,_,_,(before,after)=ctl.expected([list(range(384))]*2)
        for slot in (0,1):
            for code,row in enumerate(selected(slot)):
                self.assertEqual(int(np.count_nonzero(before[row])),288*int((code>>2)!=((code>>1)&1)))
                self.assertEqual(int(np.count_nonzero(after[row])),288*int((code>>2)!=(code&1)))
        self.assertEqual(d["twins"],11)

    def test_order(self):
        groups=[(i,{"swap":bool(i%2)}) for i in range(226)]
        a=orders(groups,"text")
        self.assertEqual(sum(v for v,b in a),113)
        self.assertTrue(all(b for v,b in a))
        groups[0][1]["swap"]=True
        with self.assertRaises(AssertionError):orders(groups,"text")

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
        for row,(w,_,s) in zip(masks,ROWS):
            self.assertEqual(row,list(range(w))+list(range(384,384+288-w)))
        exchange=list(range(9,18))+list(range(9))
        for pre in (True,False):
            values=recipe(exchange,pre)
            for i,(_,first,second) in enumerate(values):
                self.assertEqual(288,first+second)
                self.assertEqual(first,ROWS[exchange[i]][1 if pre else 2])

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
