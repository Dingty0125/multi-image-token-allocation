"""Image-only decision text for unchanged reader suffixes."""
from polar_design3 import base,request

def ordinal(i,question):
    if i not in (0,1):raise ValueError('select a single physical image')
    return ('Use only the first image. Ignore the second image.' if i==0 else
            'Use only the second image. Ignore the first image.')+' '+question
def asks(full,suffix):
    # This interface is given only the input string and, for the first case, its suffix.
    assert full.endswith(' '+suffix)
    field=full[:-1-len(suffix)]
    wrapper=lambda s:'Read this instruction. '+s+' Does this image satisfy the instruction? Answer Yes or No.'
    return [wrapper(field),wrapper(full)]
def commands(src,rows):
    question=base(src,rows)
    pp=[request(src,rows,j//2,j%2) for j in range(4)]
    return [ordinal(i,question) for i in (0,1)],[asks(q,question) for q in pp]
