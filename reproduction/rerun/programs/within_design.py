"""All preferences are indexed in display order before scoring."""
MODES=('P','R','T','L','D','U','F','G')
PLAN=((None,'B'),)+tuple((j,m) for j in range(2) for m in MODES)
FAMILY=('P-B','R-B','T-B','R-T','P-R','interaction','D-U','D-B','F-G','G-B','L-B','L-P')
METRICS=('tv','delta_a','delta_v','a','v','target_step','achieved','zeros','up','down')
CHECKS=('simplex','min','weight','anchors','future','match_du','match_fg','live_v')
def orient(j):
    assert j in (0,1)
    return {'B':0,**{v:i for i,(z,v) in enumerate(PLAN) if z==j}}

