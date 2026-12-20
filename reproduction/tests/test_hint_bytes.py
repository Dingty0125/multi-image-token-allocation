"""Offline tests of direction, isolation, paired words and annotation use."""
from copy import deepcopy
import unittest
from rerun import hint_check as h
from hint_design import prompts,orders
from photo_match_design import prompts as render


class Alignment(unittest.TestCase):
    def setUp(self):
        self.ids=[11,12,13]
        self.field=dict(full=789,retained=309,user=3,ids=self.ids.copy(),added=5)
        def pack(v):
            return dict(user=v+[86,87,88],suffix=len(v)+8,
                        pack=dict(pos_sha=str(len(v)),start=15,end=70+len(v),full_len=794+len(v)))
        self.samples=[pack([])]+[pack([21,22,23,x,25]) for x in self.ids]

    def test_alignment(self):
        fields=h.siblings(self.samples,self.field)
        self.assertEqual([z[3] for z in fields],self.ids)

    def test_drift(self):
        for path,value in [(("pack","pos_sha"),"bad"),(("user",0),44),(("user",3),12),
                           (("user",4),98),(("user",7),43)]:
            data=deepcopy(self.samples)
            data[3][path[0]][path[1]]=value
            with self.assertRaises(AssertionError):h.siblings(data,self.field)
        for k in ("user","full","retained","added"):
            field=deepcopy(self.field)
            field[k]+=1
            with self.assertRaises(AssertionError):h.siblings(self.samples,field)
        data=deepcopy(self.samples)
        for r in data[1:]:r["user"][-1]=17
        with self.assertRaises(AssertionError):h.siblings(data,self.field)

    def test_unequal(self):
        self.samples[1]["user"].append(70)
        with self.assertRaises(ValueError):h.siblings(self.samples,self.field)


class Directions(unittest.TestCase):
    def test_order_and_owner(self):
        for k in (0,1):
            pair=[dict(q="How many are open?") for _ in range(2)]
            pair[k].update(query="tie")
            base=render(pair)
            self.assertIn("necktie.",base[0])
            raw=prompts(dict(prompts=base))
            self.assertEqual(raw[::4],base)
            ref=dict(ref=pair,positions=[2*k,2*k+1],slots=[[k^j^d for j in range(2)] for d in range(2)])
            for j in (0,1):
                for w,s in enumerate(("","Preview choice: unknown.\n","Preview choice: first.\n","Preview choice: second.\n")):
                    self.assertEqual(raw[4*j+w],s+base[j])
                for d in (0,1):self.assertEqual(h.cue_side(base[j],ref,j,d),k^j^d)
            with self.assertRaises(AssertionError):prompts(dict(prompts=base[::-1]))
            ref["slots"][1][1]^=1
            with self.assertRaises(AssertionError):h.cue_side(base[1],ref,1,1)

    def test_choice_barrier(self):
        for scores,slots in (([2.,2.],[0,0]),([2.,3.],[1,0]),([4.,-1.],[0,1])):
            self.assertEqual([h.direction(scores,j) for j in (0,1)],slots)
        data=[(i,dict(swap=bool(i%2))) for i in range(174)]
        layout=orders(data,"hint")
        self.assertEqual(layout,[(bool(i%2),True) for i in range(174)])
        data[0][1]["swap"]=True
        with self.assertRaises(AssertionError):orders(data,"hint")


if __name__=="__main__":unittest.main()
