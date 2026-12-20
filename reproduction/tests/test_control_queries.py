"""Counterexamples, leakage guards and property tests. No outside records required."""
import unittest
from itertools import product
from analysis import control_queries as q,control_budget as b,gain_queries as s,control_validation as v
from rerun.control_projection import extract,independent,schedule


class Poison:
    def __getitem__(self,index):
        raise AssertionError("a hidden field was accessed")


class Record:
    def __init__(self,values):
        self.allowed=values
        self.read=[]
    def __getitem__(self,index):
        if index not in self.allowed:raise AssertionError("unrequested control")
        self.read.append(index)
        return self.allowed[index]


class Queries(unittest.TestCase):
    def test_queries(self):
        def needs(domain,a,b):
            bits=q.evidence(domain,a,b)
            self.assertEqual(bits,independent(domain,a,b))
            return tuple(q.request_controls(domain,a,b,f) for f in q.RULES)
        self.assertEqual(needs("cord","12.00","12"),(False,True,True))
        self.assertEqual(needs("cord","bad","12.00"),(True,True,True))
        self.assertEqual(needs("cord","bad"," "*121+"12"),(False,True,True))
        self.assertEqual(needs("cord","30","0"),(True,True,True))
        self.assertEqual(needs("cord","0.0","0"),(False,True,True))
        self.assertEqual(needs("photo","two","2"),(False,True,True))
        self.assertEqual(needs("photo","cat","the"),(False,True,True))
        self.assertEqual(needs("photo","dog",""),(False,False,False))
        self.assertEqual(needs("mp","ß","ss"),(True,True,True))
        self.assertEqual(needs("mp","x","NONE "),(False,False,False))
        self.assertEqual(needs("mp"," a ","A"),(False,False,False))
        self.assertTrue(q.request_controls("unknown","a","a"))
        self.assertTrue(q.request_controls("photo","a","a","unverified"))
        self.assertTrue(q.request_controls("cord","1","2","score","raw"))
        self.assertRaises(TypeError,q.evidence,"mp","B",None)
        self.assertRaises(TypeError,q.request_controls,"photo",None,"Y")
        self.assertRaises(ValueError,q.grade_query,float("nan"),1.)
        self.assertRaises(ValueError,q.grade_query,0.,None)
        self.assertRaises(ValueError,q.text_query,1,"score","form")
        self.assertRaises(ValueError,b.decisions,31,((0,1),(0,0)))
        self.assertFalse(q.grade_query(1,1))
        self.assertTrue(q.grade_query(0.,.5))
        norm,parse=q.cleaners()
        for x,y,target,expect in [("12.00","12","12",(False,True)),("bad","12.00","12",(True,False))]:
            ca=[parse(i)==parse(target) for i in (x,y)]
            cb=[i.strip().casefold()==target.strip().casefold() for i in (x,y)]
            self.assertEqual((ca[1]>ca[0],cb[1]>cb[0]),expect)
        from rerun.programs import mp_design
        self.assertEqual(mp_design.grade("xb",["ab"])["anls"],.5)
        self.assertEqual(mp_design.grade("none",["none"])["correct"],0)

    def test_projection(self):
        e=schedule(384,96)
        for i in (0,1):
            opt=[Poison() for _ in range(14)]
            opt[7]={"pred":"10.00","margin":Poison()}
            opt[10+3*i]={"pred":"10","capped":Poison()}
            y=extract(opt,e,i,"cord","f1")
            self.assertEqual(y,q.evidence("cord","10.00","10"))
            for j in set(range(14))-{7,10+3*i}:opt[j]={"pred":"unrelated"}
            self.assertEqual(y,extract(opt,e,i,"cord","f1"))
        z=Record({0:1,6:1})
        table=[dict(slot=1,group=0,score=z,exact=Poison(),annotated=Poison())]
        part,info=s.project(table,"n1",bytes([0]),"score")
        self.assertEqual(z.read,[0,6])
        self.assertEqual(info["M"],0)
        self.assertEqual(part["score"][0][-1],(1,None,None,1))
        self.assertEqual(s.single(part["score"][0][-1])[-1],0)
        self.assertRaises(AssertionError,s.project,table,"n1",bytes([1]),"score")
        self.assertRaises(ValueError,s.project,table,"n1",bytes([2]),"score")
        z=Record({0:0,6:1,2:1,4:0})
        table[0]["score"]=z
        part,_=s.project(table,"n1",bytes([1]),"score")
        self.assertEqual(z.read,[0,6,2,4])
        self.assertEqual(s.single(part["score"][0][-1])[-1],1)
        self.assertRaises(ValueError,s.single,(0,None,0,1))

    def test_budget_isolation(self):
        z=Record({7*j+i:j%2 for j in range(7) for i in (0,5)})
        x=dict(group=0,slot=0,score=z,exact=z,annotated=Poison())
        self.assertEqual(b.bo([x])[0][:3],(0,0,0))
        self.assertEqual(set(z.read),set(z.allowed))
        fixed=q.evidence("mp","donor","target")
        first=b.decisions(fixed,((0.,1.),(.5,.5)))
        last=b.decisions(fixed,((0.,0.),(0.,1.)))
        for stage in q.STAGES[:-1]:
            for rule in q.RULES:self.assertEqual(first[stage,rule],last[stage,rule])
        self.assertNotEqual(first["graded","score"],last["graded","score"])

    def test_thresholds(self):
        for x in product((0,.5,.75,1.),repeat=4):
            y=s.single(x)
            self.assertEqual(y,v.level(x))
            if x[3]<=x[0]:
                self.assertEqual(y,s.single((x[0],None,None,x[3])))
        for pair in product(product((0,.5,1.),repeat=4),repeat=2):
            self.assertEqual(s.linked(*pair),v.pair(*pair))
        self.assertEqual(s.single((.5,1.,.75,.75))[-1],0.)
        self.assertEqual(s.linked((0,1,0,.5),(.5,0,1,1))[0],0.)
        x=(0,0,1,1)
        y=(0,1,0,1)
        for a,c,sign in [(x,y,1),(y,x,-1)]:
            z=s.transition(s.linked(a,c),s.finish(s.single(a)),s.finish(s.single(c)))
            self.assertEqual(z["forward"]-z["reverse"],sign)
            self.assertEqual(z["shared"],2*sign)
        neutral=(0,None,None,0)
        self.assertEqual(s.linked(x,neutral)[5],1)
        self.assertEqual(s.linked(neutral,x)[4],-1)
        # Hidden grades can reverse A, or become required after changing O.
        u,v1=(0,0,1,0),(0,1,0,0)
        self.assertEqual(s.single(u),s.single(v1))
        self.assertNotEqual(u[1]-u[2],v1[1]-v1[2])
        self.assertNotEqual(s.single((*u[:3],1)),s.single((*v1[:3],1)))

    def test_groups(self):
        empty=(1,None,None,0)
        work=[(0,0,empty),(1,0,empty),(2,1,(0,1,0,1))]
        self.assertEqual(s.finish(s.reduce_rows(work)[2])["H"],.5)
        self.assertIsNone(s.finish(s.reduce_rows(work[:2])[2])["R"])
        self.assertRaises(ValueError,s.reduce_rows,work[:1],work)
        self.assertRaises(ValueError,s.reduce_rows,work,[(0,2,empty),*work[1:]])
        self.assertRaises(ValueError,s.reduce_rows,[work[0],work[0]])
        self.assertRaises(ValueError,s.reduce_rows,[])


if __name__=="__main__":unittest.main()
