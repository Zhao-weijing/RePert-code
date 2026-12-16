"""S5. Empirical percentiles over the identifiers used in each main panel."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parents[1]
df=pd.read_csv(D/'input/distributions.csv')
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.linewidth':.65,'xtick.labelsize':8.5,'ytick.labelsize':8.5})
fig=plt.figure(figsize=(7.12,6.7))
colors=['#707070','#4F3A86','#BC550E']
def box(ax,x,r,c,w=.23):
    v=dict(med=r['median'],q1=r.q1,q3=r.q3,whislo=r.p05,whishi=r.p95)
    ax.bxp([v],positions=[x],widths=w,showfliers=False,patch_artist=True,manage_ticks=False,
           boxprops=dict(edgecolor=c,facecolor=mpl.colors.to_rgba(c,.19),lw=.9),
           whiskerprops=dict(color=c,lw=.85),capprops=dict(color=c,lw=.85),medianprops=dict(color=c,lw=1.3))
def axis(x,y,w,h,zero):
    a=fig.add_axes([x,y,w,h])
    a.spines[['top','right']].set_visible(False)
    a.spines[['bottom','left']].set_color('#505050')
    a.tick_params(length=2,pad=2)
    a.yaxis.set_major_locator(MaxNLocator(5))
    a.set_axisbelow(True)
    a.grid(axis='y',color='#e6e6e6',lw=.5)
    if zero:a.axhline(0,color='#767676',lw=.65,ls='--',zorder=0)
    return a
def letter(x,y,t):fig.text(x,y,t,weight='bold',fontsize=12,va='top')
letter(.005,.995,'a');letter(.657,.995,'b')
a=axis(.085,.733,.532,.211,True)
names=['BBBC047 CP','cpg0004 CP','BBBC047 GE']
for k,(group,c) in enumerate(zip(names,['#145598','#457CCA','#2E7D32'])):
 for i in range(2 if k==2 else 3):
    x=k*3.6+i
    r=df[(df.panel=='a')&(df.group==group+' '+str(i+1)+'R')].iloc[0]
    box(a,x,r,c,.56)
 a.text(k*3.6+(1 if k<2 else .5),-.19,group,transform=a.get_xaxis_transform(),ha='center',fontsize=8.4,color=c)
a.set_xlim(-.63,8.83);a.set_xticks([0,1,2,3.6,4.6,5.6,7.2,8.2],['1R','2R','3R']*2+['1R','2R']);a.set_ylabel('IMR gain (Fisher z)')
b=axis(.747,.733,.238,.211,True)
for i,(_,r) in enumerate(df[df.panel=='b'].iterrows()):box(b,i,r,['#457CCA','#145598','#505050'][i],.48)
b.set_xticks([0,1,2],['Joint','Update','Update\\nvs joint'.replace('\\n','\n')]);b.set_ylabel('GE gain (Fisher z)');b.set_xlim(-.5,2.5)
for j,(panel,y) in enumerate([('c',.391),('d',.065)]):
 letter(.005,y+.279,panel)
 for l,(metric,title) in enumerate(zip(['full_target_pcc','delta_pcc','rmse','E'],['PCC','ΔPCC','RMSE','E (Fisher z)'])):
    ax=axis(.078+l*.245,y,.174,.217,panel=='d')
    ax.set_title((('Drop in ' if metric=='rmse' else 'Gain in ') if j else '')+title,fontsize=9,pad=5)
    for i in range(3):
        for m,method in enumerate(['Raw','EB+Residual','IMR+Residual']):
            if j and not m:continue
            r=df[(df.panel==panel)&(df.metric==metric)&(df.group==str(i+2)+'R')&(df.method==method)].iloc[0]
            box(ax,i+((m-1)*.27 if not j else (m-1.5)*.34),r,colors[m],.212 if not j else .265)
    ax.set_xticks(range(3),['2R','3R','4R']);ax.set_xlim(-.5,2.5)
fig.legend([Line2D([0],[0],lw=3,color=c) for c in colors],['Raw','EB+Res','IMR+Res'],loc='upper center',bbox_to_anchor=(.52,.67),frameon=False,ncol=3,handlelength=1.45)
fig.savefig(D/'output/figureS5.pdf',metadata={'CreationDate':None})

