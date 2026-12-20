"""Fixed commands and log-odds interventions. No image identities or answers are needed."""
from relay_design import ordinal
TYPES=('original','last','target','digit','bare')
DOSE=(1,3,7,31,287,'H')
RANK='3b'
def prompt(style,slot,question):
    assert style in TYPES and slot in (0,1)
    a=('first','second')[slot];b=('first','second')[1-slot]
    use='Use only the '+a+' image.'
    skip='Ignore the '+b+' image.'
    speak={'original':use+' '+skip,'last':skip+' '+use,'target':use,'digit':'Use image '+str(slot+1)+'.','bare':''}
    out=speak[style]+' '+question if style!='bare' else question
    if style=='original':assert out==ordinal(slot,question)
    return out
def asks(question):
    return [(k,h,prompt(k,h,question)) for k in TYPES for h in range(1+(k!='bare'))]
def weight(dose):
    assert dose in DOSE
    return 288 if dose=='H' else 288*dose/(dose+1)
def recipe():
    out=[[0,144,144]]
    for k in DOSE[1:]:
        m=weight(k)
        out.extend([[0,m,288-m],[0,288-m,m]])
    assert len(out)==len(set(map(tuple,out)))==11
    return out
def row(slot,dose):
    assert slot in (0,1)
    index=0 if dose==1 else 2*DOSE.index(dose)-1+slot
    assert recipe()[index][slot+1]==weight(dose)
    return index
def ordered(s):
    return [(k,slot) for k,slot,_ in asks(s)]
def select(stats):
    assert set(stats)==set(TYPES[:-1])
    assert all(0<=v<=1 for v in stats.values())
    return max(TYPES[:-1],key=stats.get)
def comparisons():
    return tuple(t+'.'+k for t in ('P','G') for k in TYPES[:-1])+(
      'N.last-original','N.target-original','N.digit-original','N.D-original','P.D','G.D','P.D-original','G.D-original',
      'D.R7-R1','D.R31-R7','D.R287-R31','D.RH-R287')
def across():
    return tuple(t+'.'+k for t in ('P','G','R7') for k in TYPES[:-1])
assert len(set(comparisons()))==20 and len(set(across()))==12

