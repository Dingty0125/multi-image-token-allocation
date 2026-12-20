"""Report the historical text partitions and two post hoc copy checks."""
from itertools import product
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write
sys.path.insert(0,str(HERE.parent/'reproduction'))
from analysis import copy_orientation, history_strings, feature_copies


def signed(x):
    return f'${x:+d}$' if x else '0'


def bounds(r):
    return '$['+str(r['lo'])+','+str(r['hi'])+']$'


def reports():
    z=history_strings.analyze()
    assert z==load('history-strings')
    rows=[]
    for size in ('3','7'):
        group=z[size]['predicted']
        if rows:rows.append(r'\midrule')
        for run,label in zip(['initial','expanded','current'],['I','II','III'],strict=True):
            def row(field, key='all', grade='score'):
                return '/'.join(str(group[grade][run][k][run][key][field]) for k in ('96','384'))
            cells=[row(key) for key in ('different','m_only','c_only','both_right','both_wrong')]
            for g in ('score','literal'):
                cells.append(row('different','both',g))
            rows.append([size+'B' if label=='I' else '',label,*cells])
    emit('feature-strings','lcrrrrrrr',[
        r'&&\multicolumn{5}{c}{All requests}&\multicolumn{2}{c}{Common gains}\\',
        r'\cmidrule(lr){3-7}\cmidrule(lr){8-9}',
        r'Size & Run & Different & M only & C only & Both right & Both wrong & Amount & Literal \\'],
        rows,['history-strings/{3,7}/predicted/{score,literal}'],5.5,'small',1.04)


def whole():
    report=feature_copies.analyze()
    assert report==load('feature-copies')
    sizes=('3','7')
    rows=[]
    for size,g,w in product(sizes,('score','literal'),range(2)):
        r,=[v for v in report['rows'] if v['model']==size and v['grade']==g and v['weight']==w
            and v['layout']=='V' and not v['reversed']]
        if w==0 and rows:rows.append(r'\midrule' if g=='score' else r'\addlinespace[2pt]')
        cells=[size+'B' if w==0 and g=='score' else '',
               ('Amt.' if g=='score' else 'Lit.') if w==0 else '',('C','O')[w]]
        for k in ['96','384']:
            ef=r['full']['levels'][k]['effect']
            cells+=[str(ef['intact_only'])+'/'+str(ef['copies_only']),signed(ef['net'])]
        cells.append(signed(r['full']['reduction']['net']))
        cells.extend(bounds(r[n]['reduction']) for n in ['full','outside','isolated'])
        rows.append(cells)
    emit('feature-width','llcrrrrrrrr',[
        r'&&& \multicolumn{2}{c}{96 sites}&\multicolumn{2}{c}{384 sites}&&\multicolumn{3}{c}{Flag range for drop}\\',
        r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}',
        r'Size & Grade & Arm & $+/-$ & Net & $+/-$ & Net & Drop & Full & Outside & Isolated \\'],
        rows,['feature-copies/rows'],4.0,'small',1.04)


def mirror():
    report=copy_orientation.analyze()
    assert report==load('copy-orientation')
    extra=load('feature-copies')
    rows=[]
    for size,g,k in product(('3','7'),('score','literal'),(96,384)):
        r,=[v for v in report['rows'] if v['model']==size and v['grade']==g and v['width']==k
            and v['scope']=='full']
        base,=[v for v in extra['rows'] if v['model']==size and v['grade']==g and v['weight']==0
               and v['layout']=='U' and not v['reversed']]
        effect=base['full']['levels'][str(k)]['effect']
        a=r['total']
        assert a['selected_vs_b']==-effect['net']
        delta={'lo':-effect['hi'],'hi':-effect['lo']}
        if k==96 and rows:rows.append(r'\midrule' if g=='score' else r'\addlinespace[2pt]')
        cells=[size+'B' if k==96 and g=='score' else '',
               ('Amt.' if g=='score' else 'Lit.') if k==96 else '',str(k)]
        cells.extend(str(a[j]) for j in ('baseline','selected','opposite'))
        cells.extend([signed(a['selected_vs_b']),bounds(delta),
                      str(a['selected_only'])+'/'+str(a['opposite_only']),
                      signed(a['net']),bounds(a),signed(min(s['lo'] for s in r['prompt']))])
        rows.append(cells)
    emit('feature-mirror','llrrrrrrrrrr',[
        r'&&& \multicolumn{3}{c}{Correct}&\multicolumn{2}{c}{Against B}&\multicolumn{4}{c}{Against R}\\',
        r'\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-12}',
        r'Size & Grade & $K$ & B & S & R & $S-B$ & Flags & S/R only & $S-R$ & Flags & Min. \\'],
        rows,['copy-orientation/rows','feature-copies/rows'],3.6,'small',1.04)


if __name__=='__main__':
    reports()
    whole()
    mirror()
    write('feature-tables',LOCATORS)
    print(list(LOCATORS))
