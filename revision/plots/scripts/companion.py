"""Generate S6 from Supplementary Data 1 or from the packaged data."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parents[1]
file=D/'input/S6.csv'
if len(sys.argv)>1:
 import zipfile
 z=zipfile.ZipFile(sys.argv[1])
 def read(name):
    return pd.read_csv(z.open('Source_Data/'+name),compression='gzip' if name.endswith('gz') else None)
 rows=[]
 def add(panel,group,arm,x):
    assert x.notna().all()
    rows.extend((panel,group,arm,j,v) for j,v in enumerate(x,1))
 t=read('F2_3/fig23_per_compound.csv.gz')
 for (group,arm),g in t[t.panel=='2e'].groupby(['setting','arm']):
    add('a',group.split()[2],arm,g.mAP_at_33)
 for setting,g in t[t.panel.eq('3a')&~t.setting.str.startswith('Seed')].groupby('setting'):
    q=g.pivot(index='compound',columns='arm',values='z')
    if '3,538' in setting: add('b','Matched','GE → CP',q['Correct GE']-q['Condition-matched foreign GE'])
    elif '4,023' in setting:
        for label,k in [('Target only','P0'),('Shuffled','Shuffled GE')]:add('b',label,'GE → CP',q['Correct GE']-q[k])
    else:
        for label,k in [('Target only','frozen_P0'),('Shuffled','shuffled_CP'),('Matched','matched_foreign_CP')]:add('b',label,'CP → GE',q.correct_CP-q[k])
 q=read('F4/morphology_compounds.csv')
 for e,g in q[q.endpoint.str.endswith('_z') & q.endpoint.ne('All241_z')].groupby('endpoint'):add('c',e[:-2],'ReCA - Raw',g.ReCA-g.Raw)
 q=read('S2/drug_metrics.csv').query("endpoint=='cold_confirmation'")
 for e,g in q.groupby('target_cell_line'):
    v=g.pivot(index='drug',columns='arm',values='same_foreign_excess_fisher_z')
    add('d',e,'ReCA - Raw',v.reca-v.raw)
 t=read('S3/per_query.csv')
 expected=read('S3/contrasts.csv').set_index('endpoint').point
 for e,g in t.groupby('endpoint'):
    if e=='confirmed_activity_ap':
        metrics={}
        for arm,h in g.groupby('method'):
            vals=[]
            for seed,b in h.groupby('seed'):
                a=b.groupby('value').label.agg(['size','sum']).sort_index(ascending=False)
                prec=a['sum'].cumsum()/a['size'].cumsum()
                vals.append(pd.Series(b[b.label.eq(1)].value.map(prec).values,index=b[b.label.eq(1)].query_id.str.split('|',n=1).str[1]))
            x=pd.concat(vals,axis=1).mean(axis=1)
            assert len(x)==20
            add('e',arm,'Precision',x)
            metrics[arm]=x.mean()
        assert abs(metrics['ReCA']-metrics['Raw']-expected[e])<1e-9
    else:
        a=g.groupby(['compound','seed','method']).value.mean().unstack()
        vals=(a.ReCA-a.Raw).groupby(level=0).mean()
        assert abs(vals.mean()-expected[e])<1e-9
        add('f',{'moa_map':'Mechanism','target_map':'Target','reactome_target_neighbour_map':'Pathways'}[e],'ReCA - Raw',vals)
 pd.DataFrame(rows,columns=['panel','group','series','index_within_series','value']).to_csv(file,index=False)
df=pd.read_csv(file)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'Arial','font.size':9,'axes.linewidth':.7})
fig=plt.figure(figsize=(7.12,6.8))
grey,purple,orange,green,blue='#676767','#77539B','#BC550E','#30813B','#175997'
rng=np.random.default_rng(164)
def panel(letter,x,y,w,h,groups,arms,c,title,legend=False):
 ax=fig.add_axes([x,y,w,h])
 ax.spines[['right','top']].set_visible(False)
 ax.grid(axis='y',lw=.5,color='#e6e6e6');ax.set_axisbelow(True)
 ax.tick_params(length=2,pad=2,labelsize=8.3)
 fig.text(x-.08,y+h+.042,letter,weight='bold',fontsize=12,va='top')
 ax.set_ylabel(title,labelpad=2)
 ax.set_xticks(range(len(groups)),[g.replace('Cross-channel','Cross-\nchannel') for g in groups])
 ax.set_xlim(-.55,len(groups)-.45)
 if letter not in 'ae':ax.axhline(0,color=grey,lw=.6,ls='--')
 for i,g in enumerate(groups):
    for k,m in enumerate(arms):
        a=df[(df.panel==letter)&(df.group==g)&(df.series==m)].value.to_numpy()
        assert len(a),(letter,g,m)
        off=.75/len(arms);pos=i+(k-(len(arms)-1)/2)*off
        col=c[k] if len(c)==len(arms) else c[i]
        if letter in 'def':
            ax.scatter(pos+rng.uniform(-.18,.18,len(a)),a,s=6 if letter!='f' else 3,fc=col,ec='none',alpha=.72 if letter!='f' else .48)
            ax.plot([pos-.24,pos+.24],[a.mean()]*2,color='#222222',lw=1.3)
        else:
            ax.boxplot(a,positions=[pos],widths=off*.77,showfliers=False,whis=(5,95),manage_ticks=False,patch_artist=True,
              boxprops=dict(ec=col,fc=mpl.colors.to_rgba(col,.19)),whiskerprops=dict(color=col),capprops=dict(color=col),medianprops=dict(color=col,lw=1.4))
 if legend:ax.legend([mpl.patches.Patch(fc=mpl.colors.to_rgba(t,.17),ec=t) for t in c],['Input mean','ReCA','cpDistiller-C'] if letter=='a' else arms,loc='lower center',bbox_to_anchor=(.5,1),frameon=False,ncol=3,fontsize=8,columnspacing=.7,handlelength=1.2,handletextpad=.4)
panel('a',.09,.731,.375,.203,['1R','2R','3R'],['Raw','ReCA','cpDistiller-C'],[grey,orange,'#303030'],'Retrieval (AP@33)',True)
panel('b',.596,.731,.38,.203,['Target only','Shuffled','Matched'],['GE → CP','CP → GE'],[green,blue],'Gain (Fisher z)',True)
panel('c',.09,.409,.886,.199,['Macro','DNA','RNA','ER','Mito','AGP','Shape','Cross-channel'],['ReCA - Raw'],[orange],'Gain (Fisher z)')
panel('d',.09,.08,.24,.205,['A549','K562','MCF7'],['ReCA - Raw'],[orange],'Change in specificity')
panel('e',.446,.08,.167,.205,['Raw','ReCA'],['Precision'],[grey,orange],'Precision at a hit')
panel('f',.73,.08,.249,.205,['Mechanism','Target','Pathways'],['ReCA - Raw'],[orange],'Change in AP')
fig.savefig(D/'output/figureS6.pdf')
print(df.groupby(['panel','group','series']).value.agg(['size','mean']))
