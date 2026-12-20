"""All integer weights and site counts on the selected example, in their original units."""
import sys
from main_tables import LOCATORS,emit
from series import HERE,read,write,load
sys.path.insert(0,str(HERE.parent/'reproduction'))
from analysis.dense_agreement import study,ranges


def labels(seq,step):
    codes=[]
    for a,b in seq:
        assert a%step==b%step==0 and a<=b
        codes.append(str(a//step)+(('--'+str(b//step)) if b>a else ''))
    return ', '.join(codes) or r'$\varnothing$'


def integer():
    data=study(read("receipts/dense-case"))
    assert data==load('dense-agreement')
    rows=[]
    for k in (96,384):
        if rows:rows.append(r"\addlinespace[3pt]")
        for arm in 'MC':
            for zeros in ([False,True] if arm=='M' else [False]):
                code=arm+str(k)+('.including_suppression' if zeros else '')
                ordinary=data['amount'][code]
                assert data['union'][code]==ordinary
                labels_by_grade=[('Both',ordinary)] if data['string'][code]==ordinary else [
                                    ('Amt.',ordinary),('Lit.',data['string'][code])]
                for field,v in labels_by_grade:
                    a,b=v['singleton'],v['nine']
                    step=v['step']
                    assert a['actions']==b['actions']==(k-1 if arm=='C' else 383+2*zeros)
                    q=v['shared']
                    hits=[labels(x['successes'],step) for x in (a,b)]
                    flags=[labels(ranges(x['flags'],step),step) for x in (a,b)]
                    bounds=[q[key]['n'] for key in ('forced','observed','possible')]
                    rows.append([k,'$'+arm+(r'^{*}' if zeros else '')+'$',field,a['actions'],
                                 *hits,*flags,*bounds])
    emit('integer-solutions','rllrllllrrr',[
         r'&&&& \multicolumn{2}{c}{Successful settings} & \multicolumn{2}{c}{Flagged settings} & \multicolumn{3}{c}{Common count} \\',
         r'\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}',
         r'$K$ & Read & Grade & Total & Single & Nine & Single & Nine & Min & Obs. & Max \\'],
         rows,['dense-agreement/amount','dense-agreement/string'],3.2,'footnotesize',1.08)


if __name__=='__main__':
    integer()
    write('integer-tables',LOCATORS)
    print(list(LOCATORS))
