"""A sign audit for a uniformly shuffled finite list of fixed, equally weighted group scores.

This module needs only the standard library. See SAMPLED_AUDIT.md for the assumptions.
It tests the finite-panel contrast. It gives no assurance for a new population.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import SystemRandom


STAKES=(1,2,4,6,7)  # denominator 8
DIRECTIONS=(-1,1)


@dataclass(frozen=True)
class Decision:
    sign: int
    groups: int
    reason: str
    net: int


class SignAudit:
    """Stream ONE score column in a uniform random permutation, without replacement.

    Pass the number of predeclared columns in the family to every instance.
    A score is the count of M successes minus the count of C successes on a group.
    Do not inspect, replace, skip, redraw or reorder a sampled group.
    """
    def __init__(self,size,per_group=8,columns=8,risk=Fraction(1,20)):
        if not all(type(x) is int and x>0 for x in (size,per_group,columns)):
            raise ValueError("positive integer sizes required")
        if type(risk) is not Fraction or not 0<risk<1:
            raise ValueError("risk must be a Fraction strictly between zero and one")
        self.size=size
        self.per_group=per_group
        self.threshold=2*columns/risk
        self.net=0
        self.seen=0
        self.eligible=True
        self.products={d:[Fraction(1)]*len(STAKES) for d in DIRECTIONS}
        self.decision=None

    def mixture(self,d):
        return sum(self.products[d],Fraction())/len(STAKES)

    def observe(self,net):
        if self.decision is not None:raise RuntimeError('decision already taken')
        u=self.per_group
        if type(net) is not int or abs(net)>u:raise ValueError('invalid group net')
        left=self.size-self.seen
        bound=u*left
        # 1+u_t in the proof equals (bound-d*self.net)/bound before observing net.
        if self.eligible and abs(self.net)<bound:
            for d in DIRECTIONS:
                ratio=Fraction((u+d*net)*left,bound-d*self.net)
                for j,b in enumerate(STAKES):
                    self.products[d][j]*=1+Fraction(b,8)*(ratio-1)
        self.seen+=1
        self.net+=net
        reason=None
        if self.seen==self.size:
            reason='census'
        elif abs(self.net)>u*(left-1):
            reason='exact'
        if reason:
            sign=(self.net>0)-(self.net<0)
            self.decision=Decision(sign,self.seen,reason,self.net)
        elif self.eligible:
            hits=[d for d in DIRECTIONS if self.mixture(d)>=self.threshold]
            if len(hits)==2:self.eligible=False
            elif hits:self.decision=Decision(hits[0],self.seen,'bet',self.net)
        return self.decision


def audit(groups,labels,measure,per_group=8):
    """Audit fixed columns on fresh, uniform groups with simultaneous 5% risk.

    measure(group, label) returns a signed integer. It must be deterministic given
    these arguments. Recreate the fixed execution shape for every request.
    """
    ids=list(groups)
    names=list(labels)
    if len(ids)!=len(set(ids)) or len(names)!=len(set(names)) or not ids or not names:
        raise ValueError('unique, nonempty groups and columns required')
    tests={k:SignAudit(len(ids),per_group,len(names)) for k in names}
    SystemRandom().shuffle(ids)
    log=[]
    for g in ids:
        scores={}
        for k,t in tests.items():
            if t.decision is not None:continue
            scores[k]=measure(g,k)
            t.observe(scores[k])
        log.append((g,scores))
        if all(t.decision is not None for t in tests.values()):break
    return {k:t.decision for k,t in tests.items()},log

