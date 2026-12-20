"""Reject inconsistent checks and independently decode complete forced traces."""
from copy import deepcopy
import unittest
from rerun.hint_check import vision_evidence,forced_evidence,require_agreement
from rerun.hint_decode import forced


class Tokenizer:
    def __len__(self):return 151665
    def decode(self,ids,skip_special_tokens):
        # Ignore special tokens, including an early stop. The ordinary
        # decoder would discard everything after it.
        assert skip_special_tokens
        return "".join("x" for v in ids if v==7)


class Evidence(unittest.TestCase):
    def setUp(self):
        row=dict(capped=True,pred="x"*23,generated=24,tokens=[99]+[7]*23,gaps=[1.]*24)
        self.batch=dict(rows=[{"pack":{"ids":True}} for _ in range(9)],
                        stress=dict(answers=[deepcopy(row) for _ in range(18)]))
        self.view=dict(layer=31,order_sha="a"*64,mean=1.,out_cosine=.9997,merger=True)

    def test_vision(self):
        v=self.view
        vision_evidence([v,v],True)
        for k,x in [("merger",False),("out_cosine",.999),("out_cosine",float("nan")),
                    ("mean",1.1),("layer",29)]:
            with self.assertRaises(AssertionError):vision_evidence([v,dict(v,**{k:x})],True)
        with self.assertRaises(AssertionError):vision_evidence([v,v],False)

    def test_pack(self):
        forced_evidence(self.batch)
        self.batch["rows"][-1]["pack"]["ids"]=False
        with self.assertRaises(AssertionError):forced_evidence(self.batch)

    def test_forced(self):
        tok=Tokenizer()
        self.assertEqual(forced(self.batch,tok),18)
        for k,x in [("tokens",-1),("tokens",151665),("tokens",False),("gaps",float("inf")),
                    ("gaps",float("nan")),("gaps",-1)]:
            a=deepcopy(self.batch)
            a["stress"]["answers"][-1][k][-1]=x
            with self.assertRaises(AssertionError):forced_evidence(a)
            with self.assertRaises(AssertionError):forced(a,tok)
        self.batch["stress"]["answers"][-1]["pred"]=""
        with self.assertRaises(AssertionError):forced(self.batch,tok)

    def test_full_tally(self):
        x=dict(group=0,display=0,iteration=1,word=3,layout_diff=dict(score=[0]*18,gaps=[1]+[0]*17),
               primary=dict(score=[1]*18),exchange=dict(score=[1]*18))
        require_agreement([x])
        y=deepcopy(x)
        y["layout_diff"]["score"][5]=1
        y["exchange"]["score"][5]=0
        z=deepcopy(y)
        z["group"]=173
        with self.assertRaises(AssertionError) as cm:require_agreement([y,x,z])
        self.assertEqual(cm.exception.args[1],dict(score=2,gaps=3))
        self.assertEqual(cm.exception.args[2],[[0,0,1,3,5,1,0],[173,0,1,3,5,1,0]])


if __name__=="__main__":unittest.main()
