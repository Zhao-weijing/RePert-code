"""Typeset supplementary tables directly from their machine-readable sources."""
from pathlib import Path
import pandas as pd
import numpy as np
from functools import lru_cache
D=Path(__file__).resolve().parent
@lru_cache(None)
def read(path):
    return pd.read_csv((D/('Source_Data' if path.startswith(('S','F')) else 'Additional_Data')/path).with_suffix('.csv'))
def f(x,n=4,sign=False):
    if isinstance(x,str):return x
    return '$'+format(x,('+' if sign else '')+f'.{n}f')+'$'
def ci(row,n=4,sign=True):
    m,l,h=row
    return '$'+format(m,('+' if sign else '')+f'.{n}f')+r'\;['+format(l,f'.{n}f')+r',\,'+format(h,f'.{n}f')+']$'
def tbl(headers,rows,fmt=None,fs=10.8,sp=1.22):
    com=r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+(fmt or 'l'+'r'*(len(headers)-1))+r'@{}}'
    parts=[r'\par\smallskip\begingroup',r'\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{'+str(sp)+'}',r'\fontsize{'+str(fs)+'}{'+str(fs+2.1)+r'}\selectfont',r'\noindent'+com,r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
    for row in rows:
        if not row:parts.append(r'\midrule');continue
        assert len(row)==len(headers)
        parts.append(' & '.join(str(x) for x in row)+r' \\')
    parts.extend([r'\bottomrule',r'\end{tabular*}\par\endgroup\smallskip'])
    return '\n'.join(parts)
def title(n,head,cap):
    return r'\clearpage'+'\n'+r'\subsection*{Supplementary Table S'+str(n)+' | '+head+'}\n'+cap+'\n'
def para(t):
    return '\n\n'+t.strip()+'\n\n'
def t7():
    s=read('F2_3/fig23_consolidated')
    rows=[]
    def pick(panel,term,m,b):
        k=s[(s.panel==panel)&s.setting.str.contains(term,regex=False)&(s.arm==m)&(s.comparator==b)].set_index('metric')
        assert k.index.is_unique and len(k)>=2
        return k
    def add(label,p,q,a,b):
        y=pick(p,q,a,b); A=pick(p,q,a,'absolute'); B=pick(p,q,b,'absolute')
        row=[label,str(y.n.iloc[0])]
        for m in ('r','RMSE'):
            row.extend([f(B.loc[m].point),f(A.loc[m].point),ci(y.loc[m,['point','lo','hi']])])
        rows.append(row)
    for lab,term,ks in [('CP','BBBC047 CP',3),('GE','BBBC047 GE',2),('LINCS','cpg0004 CP',3)]:
        for k in range(1,ks+1):add(lab+' '+str(k)+'R','2b',term+' '+str(k)+'R','IMR','Raw')
    for k in [1,2,3]:add('ReCA '+str(k)+'R','2d',str(k)+'R','ReCA','Raw')
    add('GE to CP (all)','3a','original matched reference, 4','Correct GE','P0')
    add('CP to GE','3a','CP to GE','correct_CP','frozen_P0')
    add('CP vs fusion','3b','same held','correct_CP','direct_fusion')
    add('GE after 1R','3c','Sequential','P1_GE','P1')
    add('GE after 2R','3c','Sequential','P2_GE','P2')
    z=read('F4/morphology_paired').set_index(['endpoint','method','comparator'])
    for base in ['Raw','EB']:
        row=['Groups vs '+base,'291']
        for t in ['Macro_r','Macro_RMSE']:
            row.extend([f(z.loc[(t,base,'absolute'),'estimate']),f(z.loc[(t,'ReCA','absolute'),'estimate']),ci(z.loc[(t,'ReCA',base),['estimate','lo','hi']])])
        rows.append(row)
    text=title(7,'Profile correlation and error against held-out replicates',r"""Paired changes use the same compounds for both metrics. Higher $r$ and lower RMSE indicate closer agreement. GE to CP includes all 4,023 compounds here and the 3,538 with matched donors in Fig.~3a.""")
    for k,met in [(2,'Pearson $r$'),(5,'RMSE')]:
        z=[]
        for i,r in enumerate(rows):
            if i in [8,11,16]:z.append([])
            z.append(r[:2]+r[k:k+3])
        text+=tbl(['Comparison','$n$','Baseline','Method',met+r' change [95\% CI]'],z,fs=10.1,sp=1.045)
    text+=para(r"""The first eight rows compare IMR with Raw. The next three compare ReCA with Raw on the eight-method benchmark. CP and GE denote BBBC047. Group rows compare ReCA with Raw or EB in LINCS. Changes are method minus baseline.""")
    return text
def t8():
    s=read('F2_3/BBBC047-joint_paired').query("stratum=='all'").set_index(['label','metric'])
    text=title(8,'Joint evaluation of calibration and the expression update',r"""The same 1,642 dose-matched conditions from 1,254 connectivity groups were evaluated against CP references on 36 held-out plates. The first block gives absolute scores. The second reports paired changes in $r$ and RMSE with 95\% intervals.""")
    names=['Raw','Raw+GE','Raw+GE_shuffle','Raw+GE_foreign','ReCA','ReCA+GE','ReCA+GE_shuffle','ReCA+GE_foreign']
    labs=['Raw','Raw + GE','Raw + shuffled GE','Raw + other GE','ReCA','ReCA + GE','ReCA + shuffled GE','ReCA + other GE']
    rows=[[l]+[f(s.loc[(n,m),'value']) for m in ['r','rmse','fisher_z','E']] for n,l in zip(names,labs)]
    text+=tbl(['CP estimate','$r$','RMSE','Fisher $z$','$E$'],rows)
    rows=[]
    for a,b in [('GE after Raw','GE after Raw'),('GE after ReCA','GE after ReCA'),('ReCA effect without GE','ReCA vs Raw'),('ReCA effect with GE','ReCA + GE vs Raw + GE'),('interaction','Difference in GE effects'),('ReCA correct GE minus shuffle','Matched vs shuffled$^{a}$'),('ReCA correct GE minus foreign','Matched vs other$^{a}$')]:
        rows.append([b]+[ci(s.loc[(a,m),['value','ci_low','ci_high']],4 if m=='r' else 3) for m in ['r','rmse']])
    text+=tbl(['Contrast',r'Change in $r$ [95\% CI]',r'RMSE change [95\% CI]'],rows,fs=10.2)
    text+=para(r"""The interaction is the GE effect after ReCA minus the GE effect after Raw. $^{a}$Both updates start from ReCA. Other GE refers to another connectivity group with matched metadata. Errors are on the scale of the well-level feature representation used for this experiment. They should be compared within this table.""")
    text+=para(r"""We partitioned by connectivity and reserved the test reference plates across compounds. We used a single CP and a single GE acquisition group per condition. Conditions without eligible matched controls were excluded. The model learned the residual from the starting CP estimate and the expression measurement. The calibration set determined the update strength before evaluation. Using the same update design for Raw and ReCA separates the two steps within this cohort.""")
    text+=para(r"""The GE-to-CP comparison in Fig.~3a starts from a mixture of IMR and a molecular prior and uses a separately fitted GE-informed direction. Its positive result and the small increment here refer to different updating rules and evaluation cohorts. The present comparison does not establish that calibration exhausts the information in GE.""")
    return text
def t9():
    s=read('S4/ABSOLUTE').query("batch=='Overall' and support_selection!='fixed_prefix'").set_index(['study','method','metric','budget'])
    t=read('S4/PAIRED').query("batch=='Overall' and contrast_type=='added_repeat' and support_selection=='all_subsets' and method=='ReCA' and metric=='Pearson_r'").set_index('budget')
    text=title(9,'Replicate counts in JUMP and BBBC047',r"""JUMP estimates use 935 fixed structures. All possible subsets of one to four input replicates are compared with a fixed reference acquisition. The separate structure-only prediction task excludes treated profiles at inference. All scores in the first block are mean Pearson correlations.""")
    def rec(task,m):return [f(s.loc[(task,m,'Pearson_r',k),'mean']) for k in [1,2,3,4]]
    rows=[['Estimation',m]+rec('Estimation',m) for m in ['Raw','PCA','EB','IMR','ReCA']]
    rows+=[[]]+[['Prediction',m.replace('-direct',' direct').replace('+Res',' + residual')]+rec('Prediction',m) for m in ['Mean','Raw','EB-direct','IMR-direct','ReCA-direct','EB+Res','IMR+Res','ReCA+Res']]
    text+=tbl(['Task','Method','1R','2R','3R','4R'],rows,fmt='llrrrr',fs=10.2,sp=1.09)
    text+=tbl(['Additional replicate','Gain in JUMP ReCA $r$',r'95\% CI'],[[str(k)+'R vs '+str(k-1)+'R',f(t.loc[k,'difference']),f(t.loc[k,'ci_lo'])+' to '+f(t.loc[k,'ci_hi'])] for k in [2,3,4]])
    z=read('S4/BBBC047-curve_paired').query("stratum=='all' and metric=='r'").set_index('label')
    rows=[]
    for k in range(1,5):
        u=str(k)+'R '
        rows.append([u]+[f(z.loc[u+a,'value']) for a in ['Raw','EB','ReCA']]+[ci(z.loc[u+'ReCA minus EB',['value','ci_low','ci_high']])])
    text+=para(r"""The corresponding BBBC047 comparison uses 198 conditions from 197 connectivity groups with five eligible physical plates. Reference plates are excluded from development. Rows show mean $r$ and the paired change from EB.""")
    text+=tbl(['Inputs','Raw','EB','ReCA',r'ReCA minus EB [95\% CI]'],rows)
    z=read('S4/BBBC047-curve_paired').query("metric=='r'").set_index(['stratum','label'])
    rows=[]
    for n,e in [('low','weak'),('low','strong'),('high','weak'),('high','strong')]:
        g=z.loc['noise_'+n+'__effect_'+e]
        rows.append([n.capitalize(),e.capitalize(),str(g.n_conditions.iloc[0])]+[f(g.loc['ReCA '+str(k)+'R minus '+str(k-1)+'R','value'],4,True) for k in (2,3,4)])
    text+=para(r"""In BBBC047 the following changes in ReCA $r$ are stratified by replicate variability and effect size. The counts refer to conditions. Supplementary Data~1 gives the intervals.""")
    text+=tbl(['Noise','Effect','$n$','2R vs 1R','3R vs 2R','4R vs 3R'],rows,'llrrrr',fs=10.2,sp=1.12)
    text+=para(r"""Mean denotes the training-set mean. Each screen uses a fixed cohort. The observed increments are specific to these acquisition schedules.""")
    return text
def t10():
    a=read('Expression/metrics').set_index(['budget','method','metric'])
    q=read('Expression/calibration').set_index(['budget','method','ref','metric'])
    text=title(10,'Structure in held-out BBBC047 expression profiles',r"""The 1R cohort contains 657 compounds in 11 plate layouts. The 2R subset contains 313 compounds in five layouts and uses the same references. Scores compare estimates with independent GE acquisitions.""")
    metrics=['same_r','profile_RMSE','specificity_E','hallmark_r','gene_gene_r','neighbors_overlap_at10']
    rows=[]
    for k in [1,2]:
        if k==2:rows.append([])
        for m in ['Raw','PCA','IMR','EB','ReCA']:
            rows.append([f'{k}R',m]+[f(a.loc[(k,m,x),'estimate']) for x in metrics])
        for m,name in [('EBwide','EB, wider grid'),('PACwideRaw','Recalibrated')]:
            rows.append([f'{k}R',name]+[f(q.loc[(k,m,'absolute',x),'estimate']) for x in metrics])
    text+=tbl(['Input','Method','$r$','RMSE','$E$','Sets','Genes','Top 10'],rows,fmt='llrrrrrr',fs=10.45)
    text+=para(r"""Sets is the mean correlation of 44 Hallmark scores across compounds. Genes is the correlation between upper triangles of the two gene correlation matrices. Top 10 is the mean fraction of common nearest neighbours. Recalibration holds out layouts, excludes overlapping connectivity groups and expands the EB regularization grid. Both factors change together.""")
    c=read('Expression/contrasts').set_index(['budget','method','reference','metric'])
    rows=[[lab,ci(c.loc[(1,'EB','Raw',key),['difference','ci_low','ci_high']]),ci(c.loc[(1,'ReCA','Raw',key),['difference','ci_low','ci_high']])] for lab,key in zip(['Profile $r$','RMSE','Specificity','Hallmark','Gene matrix','Top 10'],metrics)]
    text+=tbl(['1R contrast',r'EB minus Raw [95\% CI]',r'ReCA minus Raw [95\% CI]'],rows,fs=10.3)
    text+=para(r"""We sampled layouts and then compounds within layouts. Resampling a correlation matrix can shift its bootstrap distribution relative to the original estimate. The intervals are percentile summaries and are especially sensitive to the small number of layouts. Supplementary Data~2 includes the full contrasts, per-set results and analyses omitting each layout in turn.""")
    return text


import json
def taskscore(k,b='',scope='all',metric='delta_pcc',method='Task+Residual'):
    loc='direct_validation' if b in ['Fixed direct','Tuned direct'] else 'validation'
    a=read('F5/'+loc+'/heldout_'+str(k)+'R').fillna({'baseline':''})
    s=a[(a['method']==method)&(a['baseline']==b)&(a['scope']==scope)&(a.metric==metric)]
    assert len(s)==1,(loc,k,b,scope,metric,method)
    return s.iloc[0]
def prob(row):return row[['estimate','ci_low','ci_high']]
def t11():
    text=title(11,'Direct and decomposed supervision in BBBC047',r"""Each comparison uses the same inputs, model capacity, training folds, seeds and test identifiers. Scores are correlations of control-subtracted profiles ($\Delta$PCC). Intervals are paired across identifiers. Each identifier contributes one score after averaging five training runs.""")
    a=read('F5/SYMMETRIC_ABLATION').query("metric=='delta_pcc'")
    rows=[]
    for k in (2,3,4):
        if rows:rows.append([])
        for r in a[a.budget==k].itertuples():
            rows.append([str(k)+'R',str(r.n_compounds),r.estimator.replace('ReCA','ReCA (profile)'),f(r.direct_mean),f(r.residual_mean),ci((r.residual_minus_direct,r.paired_ci_low,r.paired_ci_high))])
    text+=tbl(['Inputs','$n$','Estimate','Direct','With residual',r'Gain [95\% CI]'],rows,'lrlrrr',fs=10.45)
    text+=para(r"""For each row above, direct supervision trains both branches on the estimate. Decomposition assigns one branch to the estimate and the other to the residual. ReCA (profile) uses weights calibrated against separate replicates. IMR is the original single-regressor target.""")
    text+=para(r"""We next compared ReCA calibrated for the prediction task, with the residual, against the following alternatives. Each entry is a paired change in $\Delta$PCC with a 95\% interval.""")
    rows=[]
    for label,b in [('Raw','Raw'),('EB + residual','EB+Residual'),('IMR + residual','IMR+Residual'),('Profile + residual','ReCA+Residual'),('Fixed direct','Fixed direct'),('Tuned direct','Tuned direct')]:
        rows.append([label]+[ci(prob(taskscore(k,b))) if not (b=='IMR+Residual' and k==2) else 'Identical' for k in [2,3,4]])
    text+=tbl(['Comparator','2R','3R','4R'],rows,fs=9.65,sp=1.32)
    text+=para(r"""Fixed direct uses the weights selected for the decomposed predictor. Tuned direct chooses its own weights with the same validation criterion and search budget. This selected EB at every replicate count. At 2R, IMR and the task-selected component coincide. Supplementary Table~S13 reports the validation scores and the sensitivity of the selected weights.""")
    return text
def t12():
    text=title(12,'Shared inputs and prediction for distinct structures',r"""A compound identifier can be absent from development while its model inputs remain represented. The first two overlap counts below concern the exact fingerprint, alone or with the control vector. The last three columns restrict to unseen connectivity and fingerprint, then require a different fingerprint at the same dose and on the same plates.""")
    rows=[]
    for k in [2,3,4]:
        a=json.loads((D/f'Source_Data/F5/restricted_{k}R/fig5_input_and_donor_audit.json').read_text())[str(k)]
        s=taskscore(k,scope='restricted')
        rows.append([str(k)+'R']+[f'{a[n]:,}' for n in ['total_queries','test_fingerprint_also_in_development','test_exact_fp_plus_control_in_development','distinct_structure_and_fingerprint']]+[str(s.n_queries),str(s.n_structure_clusters)])
    text+=tbl(['Inputs','Test IDs','FP shared','FP + control','Distinct','Matched','Groups'],rows)
    text+=para(r"""FP, fingerprint. Distinct and Matched count identifiers. Groups counts matched connectivity groups. For this sensitivity analysis each group receives equal weight. Only the specificity score $E$ uses other compounds as references, but all metrics below use the same restricted cohort.""")
    rows=[]
    for k in [2,3,4]:
        if rows:rows.append([])
        for m,name in [('Raw','Raw'),('EB+Residual','EB + residual'),('IMR+Residual','IMR + residual'),('ReCA+Residual','Profile + residual'),('Task+Residual','Task + residual')]:
            rows.append([str(k)+'R',name]+[f(taskscore(k,'','restricted',v,m).estimate) for v in ['delta_pcc','full_target_pcc','RMSE','E']])
    text+=tbl(['Inputs','Supervision',r'$\Delta$PCC','Full $r$','RMSE','$E$'],rows,'llrrrr',fs=10.3,sp=1.12)
    rows=[]
    for lab,b in [('Raw','Raw'),('Tuned direct','Tuned direct'),('EB + residual','EB+Residual'),('IMR + residual','IMR+Residual'),('Profile + residual','ReCA+Residual')]:
        rows.append([lab]+[ci(prob(taskscore(k,b,'restricted'))) if not (b=='IMR+Residual' and k==2) else 'Identical' for k in [2,3,4]])
    text+=para(r"""Changes in $\Delta$PCC for task-calibrated ReCA with its residual relative to each comparator are shown with 95\% intervals from paired resampling of connectivity groups.""")
    text+=tbl(['Comparator','2R','3R','4R'],rows,fs=9.65)
    text+=para(r"""All predictions and weights were held fixed. This restriction changes the test population. It does not estimate how retraining on a different split would affect performance.""")
    return text
def t13():
    text=title(13,'Calibration of prediction targets on validation compounds',r"""Weights for IMR, aggregated-target IMR (Agg.) and EB sum to one. At 2R both regression estimates coincide. We report their total under IMR. The validation criterion was $\Delta$PCC. Margin is the difference from the next candidate. Frequency gives the proportion of resampled validation sets in which the same candidate ranked first.""")
    rows=[]
    for loc,lab in [('validation','With residual'),('direct_validation','Direct')]:
        s=read('F5/'+loc+'/ranked_weights').set_index(['R','rank'])
        if rows:rows.append([])
        for k in [2,3,4]:
            r=s.loc[(k,1)]; val=r.validation_delta_pcc
            rows.append([lab,str(k)+'R',f'{int(r.n_valid):,}']+[f(r[h],2) for h in ['IMR','Agg_IMR','EB']]+[f(val,5),f(val-s.loc[(k,2)].validation_delta_pcc,5),f(100*r.resample_freq,1)+r'\%'])
    text+=tbl(['Training','Inputs','$n$','IMR','Agg.','EB',r'$\Delta$PCC','Margin','Frequency'],rows,'llrrrrrrr',fs=10.0)
    text+=para(r"""The 3R margin for decomposition was only 0.00004. Several mixtures perform similarly. A shared grid point selected by averaging the three validation scores equally placed half the weight on each regression component. Test scores for these alternatives follow.""")
    rows=[]
    for lab,m in [('Profile + residual','ReCA+Residual'),('IMR + residual','IMR+Residual'),('Shared + residual','Shared+Residual'),('Task + residual','Task+Residual')]:
        rows.append([lab]+[f(taskscore(k,method=m).estimate,5) for k in [2,3,4]])
    text+=tbl([r'Test $\Delta$PCC','2R','3R','4R'],rows)
    text+=para(r"""A separate sensitivity analysis varied a single coefficient $\alpha$ in $(1-\alpha)C_{\rm profile}+\alpha C_{\rm IMR}$, keeping the residual branch. Here we minimized validation RMSE, testing fingerprints both without and with chirality. The columns headed by $\alpha$ give validation errors, and the last column gives the selected coefficient.""")
    v=read('F5/interpolation/VALIDATION_SUMMARY').query("metric=='rmse' and method!='Raw'")
    rows=[]
    for name in ['off','on']:
        if rows:rows.append([])
        for k in [2,3,4]:
            a=v[(v['mode']==name)&(v.budget==k)].sort_values('alpha').set_index('alpha')['mean']
            rows.append([name.capitalize(),str(k)+'R']+[f(x,6) for x in a]+[f(a.idxmin(),2)])
    text+=tbl(['Chirality','Inputs']+['$'+str(x)+'$' for x in (0,0.25,0.50,0.75,1)]+[r'$\alpha^*$'],rows,'llrrrrrr',fs=10.25)
    text+=para(r"""The two searches differ in objective and candidate set. The IMR endpoint is admissible in both. The selected weights describe the training procedure for a particular task and are not estimates of biological contributions.""")
    return text
def t14():
    text=title(14,'Genetic perturbations with different forms of replication',r"""In the independent-transduction experiment the predictor used gene-set annotations for a held-out target, with no measured profile for that target. The columns report mean correlation across 36,601 transcripts, root mean squared error and specificity, averaged over target genes. CV denotes five-fold prediction for 32 targets. The fixed split held out 14 HEK293FT targets.""")
    rows=[];contr=[]
    for label,cell,pth in [('K562 CV','K562','summary'),('HEK293FT CV','HEK293FT','summary'),('HEK293FT fixed','HEK293FT','holdout/summary')]:
        a=read('Genetics/'+pth).query("cell==@cell and scope=='all_genes'").set_index(['arm','metric','comparator'])
        if rows:rows.append([])
        for m,lab in [('TrainMean','Training mean'),('Raw','Raw'),('EB','EB'),('IMR','IMR'),('RePert_genetic','RePert')]:
            rows.append([label,lab]+[f(a.loc[(m,v,'absolute'),'point']) for v in ['r','RMSE','E']])
        contr.append([label]+[ci(a.loc[('RePert_genetic',v,'Raw'),['point','lo','hi']]) for v in ['r','RMSE']])
    text+=tbl(['Prediction','Training labels','$r$','RMSE','$E$'],rows,'llrrr',fs=10.5,sp=1.09)
    text+=tbl(['RePert minus Raw',r'Change in $r$ [95\% CI]',r'RMSE change [95\% CI]'],contr,fs=10.25)
    text+=para(r"""To isolate label quality, we also compared the first and second transductions of the 18 development targets. With estimation fitted on the other cell line, mean $r$ changed from 0.3749 to 0.4775 in K562 and from 0.7913 to 0.7453 in HEK293FT. The difference between the lines was already apparent before prediction.""")
    v=read('Genetics/vcc-flex/paired').query("metric=='r' and kind=='arm'").set_index('label')
    rows=[[str(k)+'R']+[f(v.loc[str(k)+'R '+m,'value']) for m in ['Raw','PCA','EB','IMR','ReCA']] for k in [1,2]]
    text+=tbl(['Technical groups','Raw','PCA','EB','IMR','ReCA'],rows)
    text+=para(r"""The Virtual Cell Challenge (VCC) comparison uses 77 held-out targets. Here at least one measurement for each target is available and the reference is another technical partition. The scores measure correlation across partitions of the same experiment. They do not measure prediction of unseen targets or reproducibility across independent transductions.""")
    return text
def generate():
    return '\n'.join(fn() for fn in (t7,t8,t9,t10,t11,t12,t13,t14))
if __name__=='__main__':print(len(generate()))

