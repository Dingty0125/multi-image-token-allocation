"""Check marginal comparisons by direct changes along the six orders."""
import csv
from fractions import Fraction as F
import io
from itertools import permutations,product
import unittest

from switch_effects import six,full,full_file,evaluate
from factor_example import FULL,columns,packet
from anchor_screen import MODES,linked,filled


ORDERS=list(permutations("KJS"))


def changes(y,order):
    status=dict.fromkeys("KJS",0)
    current=y[0]
    v={}
    for name in order:
        status[name]=1
        t=4*status["K"]+2*status["J"]+status["S"]
        v[name]=y[t]-current
        current=y[t]
    return v


def direct(y):
    return {k:sum(changes(y,o)[k] for o in ORDERS)/F(6) for k in "KJS"}


def sample(records):
    rows=[((str(g),str(j),8),v,0) for j,(g,v) in enumerate(records)]
    return rows,evaluate(full(columns(rows,"full")))


class Effects(unittest.TestCase):
    def test_orders_and_endpoints(self):
        for y in product((0,1),repeat=8):
            src,r=sample([(1,y)])
            reduced=evaluate(six(columns(src,"P"),columns(src,"Q")))
            for pop in ("overall","corrections"):
                eligible=pop=="overall" or y[0]==0 and y[-1]==1
                actual=r[pop]
                self.assertEqual(actual["eligible"],100*int(eligible))
                v=direct(y)
                self.assertEqual(actual["uniform_marginals"],{k:100*t*eligible for k,t in v.items()})
                self.assertEqual(reduced[pop]["contrasts"]["S-K"],actual["contrasts"]["S-K"])
                for name,c in actual["contrasts"].items():
                    m,n=name.split("-")
                    j=next(iter(set("KJS")-{m,n}))
                    start=changes(y,(m,n,j))[m]-changes(y,(n,m,j))[n]
                    final=changes(y,(n,j,m))[m]-changes(y,(m,j,n))[n]
                    self.assertEqual(c["alone"],100*start*eligible)
                    self.assertEqual(c["removal"],100*final*eligible)
                    self.assertEqual(c["uniform"],100*(v[m]-v[n])*eligible)
                    for p0,p1,p2 in [(F(0),F(1,2),F(0)),(F(1,10),F(1,5),F(1,2)),(1,0,0),(0,0,1)]:
                        def weighted(k):
                            a,b=sorted(set("KJS")-{k})
                            return (p0*changes(y,(k,a,b))[k]
                                    +p1*(changes(y,(a,k,b))[k]+changes(y,(b,k,a))[k])
                                    +p2*changes(y,(a,b,k))[k])
                        val=100*eligible*(weighted(m)-weighted(n))
                        self.assertEqual(val,(p0+p1)*c["alone"]+(p1+p2)*c["removal"])
                        self.assertTrue(c["low"]<=val<=c["high"])
                    winner=m if eligible and min(start,final)>0 else n if eligible and max(start,final)<0 else None
                    self.assertEqual(c["strict"],winner)

    def test_asymmetric(self):
        k=(0,0,0,0,1,1,1,1)
        either=(0,1,0,1,1,1,1,1)
        records=[(1,y) for y in (k,either,either)]
        _,r=sample(records)
        c=r["corrections"]["contrasts"]["S-K"]
        self.assertEqual((c["low"],c["high"]),(-F(100,3),-F(100,3)))
        diff=0
        for _,y in records:
            v=changes(y,("S","K","J"))
            diff+=v["S"]-v["K"]
        self.assertEqual(diff,1)
        self.assertEqual(c["uniform"]/4+F(3,4)*100*diff/3,F(50,3))

    def test_integrate_first(self):
        rows=[(0,("0.2","0.6","0","0.75","0.1","0","0","0.5")),
              (1,(1,0,0,0,1,0,1,0)),(0,(0,0,0,0,0,0,0,0))]
        _,r=sample(rows)
        c=r["corrections"]
        self.assertEqual(c["eligible"],F(15,2))
        self.assertEqual(c["contrasts"]["S-K"]["uniform"],F(15,2))
        self.assertEqual(r["overall"]["contrasts"]["S-K"]["alone"],F(-75,2))
        y=tuple(F(t) for t in rows[0][1])
        check={k:F(0) for k in "KJS"}
        for i in range(1,21):
            hits=[int(t>=F(i,20)) for t in y]
            if hits[7] and not hits[0]:
                for k,v in direct(hits).items():check[k]+=F(25,20)*v
        self.assertEqual(check,c["uniform_marginals"])

    def test_screen_packets(self):
        rows=[(("g",str(i),1),y,int(i%3==0)) for i,y in enumerate(product((0,1),repeat=8))]
        items=linked(*(columns(rows,k) for k in "PQ"))
        for mode,arms in MODES.items():
            p=packet(rows,mode)
            r=filled(items,mode,p)
            self.assertEqual(r["queried"],len(p["queries"]))
            for arm in arms:
                total=0
                for _,y,o in rows:
                    if mode.startswith("fixed"):
                        ok=y[5] and not y[0] if arm=="QP" else y[7] and not y[2]
                    else:ok=y[7] and not (y[0] or o)
                    total+=ok*(y[3 if arm[0]=="P" else 1]-y[4 if arm[1]=="P" else 6])
                self.assertEqual(r["points"][arm],F(100*total,256))

    def test_files(self):
        head=",".join(FULL)
        row="a,id,1,0,1,0,0,0,0,1,1"
        def run(h,data):return evaluate(full_file(io.StringIO(h+"\n"+data)))
        a=run(head,row)
        self.assertEqual(a,run(",".join(reversed(FULL)),",".join(reversed(row.split(",")))))
        bad=[(head,row+",0"),(head,row+"\n"+row),(head+",010",row),
             (head,row.replace(",0,0,0,",",NaN,0,0,")),(head,""),(head,row.replace("id"," "))]
        for h,x in bad:
            with self.assertRaises(ValueError):run(h,x)
        for j in range(3,11):
            z=row.split(",")
            z[j]="1.00000000000000000001"
            with self.assertRaises(ValueError):run(head,",".join(z))

    def test_separate_layouts(self):
        import factor_example as ex
        from unittest.mock import patch
        # Both layouts have the same endpoints and internally agree on S-K.
        # Cross-pairing the four control grades would give an illusory effect.
        x=[0]*18
        x[8]=x[17]=1
        y=list(x)
        for i in (14,7,5,16):y[i]=1
        data=dict(name="fxtext7",panel="text",blocks=226,exchange="all",examples=[
            dict(group=i//8,display=i//4%2,iteration=i%4,slot=0,
                 primary={"score":x},exchange={"score":y}) for i in range(1808)])
        with patch.object(ex.Path,"read_bytes",return_value=ex.gzip.compress(ex.json.dumps(data).encode())):
            a=list(ex.readings())
            b=list(ex.readings(exchange=True))
        for same in (a,b):
            r=evaluate(six(columns(same,"P"),columns(same,"Q")))
            self.assertEqual(r["corrections"]["contrasts"]["S-K"]["uniform"],0)
        for left,right in ((a,b),(b,a)):
            with self.assertRaises(ValueError):list(six(columns(left,"P"),columns(right,"Q")))
            with self.assertRaises(ValueError):
                filled(linked(columns(left,"P"),columns(left,"Q")),"fixed",packet(right,"fixed"))

        # Make every one of the six shared grades match. Only the two
        # additional anchors and the opposite allocation differ.
        for indices in (x,y):
            for i in (14,5):indices[i]=1
            for i in (7,16):indices[i]=0
        for i in (2,15,0,9):y[i]=1
        with patch.object(ex.Path,"read_bytes",return_value=ex.gzip.compress(ex.json.dumps(data).encode())):
            a=list(ex.readings())
            b=list(ex.readings(exchange=True))
        for mode in ("fixed","reverse"):
            pa,pb=packet(a,mode),packet(b,mode)
            first=linked(columns(a,"P"),columns(a,"Q"))
            second=linked(columns(b,"P"),columns(b,"Q"))
            self.assertNotEqual(filled(first,mode,pa)["points"],filled(second,mode,pb)["points"])
            self.assertNotEqual(pa["input_sha256"],pb["input_sha256"])
            with self.assertRaises(ValueError):filled(first,mode,pb)
            with self.assertRaises(ValueError):filled(second,mode,pa)

    def test_alignment(self):
        p=[("x","a",1,0,1,1,1),("y","b",1,1,0,1,0)]
        self.assertEqual(evaluate(six(p,p)),evaluate(six(p,p[::-1])))
        for k,x in [(0,"g"),(1,"new"),(2,3),(3,"1e-60"),(6,0)]:
            row=list(p[0])
            row[k]=x
            with self.assertRaises(ValueError):list(six(p,[row,p[1]]))


if __name__=="__main__":unittest.main()
