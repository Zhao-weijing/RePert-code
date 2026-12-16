"""Compare archived LINCS component estimates on the same physical views."""
import numpy as np, pandas as pd, hashlib, json, argparse
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--cp',type=Path)
p.add_argument('--gpu',action='store_true')
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
root=args.out
root.mkdir(exist_ok=True,parents=True)
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
audit={s:sha(s) for s in ['views.npz','features.csv','history.csv']}
assert audit['views.npz']=='d772e188e5a86c2cfc58b7e09fe25b4f9fce65034f4e329e2c8dbacc1f416237'
if args.cp:
    audit['cp_rows']=sha(args.cp)
    assert audit['cp_rows']=='f9d9d046b7b1fd2569f212d5b3d320968b3fa1dd86cf5c903af15cca771d3a58'
    with np.load(args.cp,allow_pickle=False) as h:
        tr=h['delta'][h['split']=='train'].astype('float64')
    cen=np.median(tr,axis=0)
    sc=1.4826*np.median(abs(tr-cen),axis=0)
    sc=np.where((sc>=1e-6)&np.isfinite(sc),sc,tr.std(axis=0))
    sc=np.where((sc>=1e-6)&np.isfinite(sc),sc,1.)
else:
    # Use the archived training-only statistics for this compact replay.
    audit['scale']=sha('fit_scale.npz')
    assert audit['scale']=='92eb9e6cf760043f648ff9cd95f468bcbeafc53ccdeff98df7ca4f83dd807928'
    with np.load('fit_scale.npz',allow_pickle=False) as scales:
        cen,sc=scales['center'],scales['scale']
        audit['cp_rows']=str(scales['source'])
m=pd.read_csv('features.csv')
m=m[m.biological_endpoint.eq('Eligible')]
idx=m.feature_index.to_numpy()
modules={k:g.feature_index.to_numpy() for k,g in m.groupby('biological_module') if len(g)>=8}
assert len(modules)==7 and len(idx)==241
keys=['raw','imr','lso','imceb','cfra','reference']
methods=['Raw','IMR','Agg-IMR','EB','ReCA']
doses=['0.04','0.12','0.37','1.11','3.33','10']
def unit(x):
    y=x-x.mean(axis=-1,keepdims=True)
    return y/np.maximum(np.linalg.norm(y,axis=-1,keepdims=True),1e-15)
def corr(x):
    u=unit(x); return (u[:-1]*u[-1:]).sum(axis=-1)
def ranks(v):
    return pd.DataFrame(v.reshape(-1,15)).rank(axis=1,method='average').to_numpy().reshape(v.shape)
if args.gpu:
    import torch
    audit.update(torch=torch.__version__,gpu=torch.cuda.get_device_name())
allrows=[]
with np.load('views.npz',allow_pickle=False) as z:
    for seed in [3407,42,2025]:
        get=lambda k:z['seed%d_%s'%(seed,k)]
        co=get('compound').astype(str);dose=get('dose').astype(str);rot=get('rotation')
        assert len(co)==3486 and len(set(co))==291
        assert all(str(s) not in r.split('|') and len(set(r.split('|')))==4 for s,r in zip(get('support_row'),get('reference_rows').astype(str)))
        x=np.stack([get(k) for k in keys]).astype('float64')
        assert np.isfinite(x).all()
        v=pd.DataFrame(dict(co=co,dose=dose,rot=rot))
        pos=v.reset_index().pivot(index=['co','rot'],columns='dose',values='index')[doses].dropna()
        i=pos.to_numpy(dtype=int)
        assert len(pos)==578
        cols={}
        pairs=np.triu_indices(6,1)
        for mod,j in list(modules.items())+[('All241',idx)]:
            arr=x[:,:,j]; r=corr(arr)
            rmse=np.sqrt(np.square(arr[:-1]-arr[-1:]).mean(axis=-1))
            for label,val in [('r',r),('RMSE',rmse),('z',np.arctanh(r))]: cols[mod+'_'+label]=val
            if mod=='All241': continue
            a=unit(arr[:,i,:])
            ds=1-(a@a.swapaxes(2,3))[:,:,pairs[0],pairs[1]]
            cols[mod+'_rho']=corr(ranks(ds))
        for label in ['r','RMSE','z','rho']:
            cols['Macro_'+label]=np.mean([cols[k+'_'+label] for k in modules],axis=0)
        if sc is not None:
            std=((x-cen)/sc)[:,:,idx]
            top=np.argsort(-abs(std),axis=-1,kind='stable')[:,:,:25]
            cols['direction']=(np.sign(np.take_along_axis(std[:-1],top[-1:],axis=-1))==np.sign(np.take_along_axis(std[-1:],top[-1:],axis=-1))).mean(axis=2)
            cols['overlap']=(top[:-1,:,:,None]==top[-1:,:,None,:]).any(axis=-1).mean(axis=-1)
        for label,val in cols.items():
            compounds=pos.index.get_level_values('co').to_numpy() if label.endswith('_rho') else co
            tbl=pd.DataFrame(val.T,columns=methods,index=compounds).groupby(level=0).mean()
            tbl['endpoint']=label;tbl['seed']=seed;tbl.index.name='compound';allrows.append(tbl.reset_index())
frame=pd.concat(allrows,ignore_index=True).groupby(['endpoint','compound'])[methods].mean().reset_index()
assert np.isfinite(frame[methods].to_numpy()).all()
old=pd.read_csv('history.csv')
checks={k+'_z':'A_module_fisher_z_'+k for k in modules}
checks.update(Macro_rho='C_macro_trajectory_spearman',All241_z='D_full_profile_fisher_z')
checks.update(direction='B_top25_direction',overlap='B_top25_overlap')
for key,term in checks.items():
    a=frame[frame.endpoint==key].set_index('compound').sort_index()
    b=old[old.endpoint==term].set_index('compound').sort_index()
    assert a.index.equals(b.index)
    audit[key]=abs(a[['Raw','ReCA']].to_numpy()-b[['raw','cfra']].to_numpy()).max()
    if audit[key]>1e-6: raise ValueError((key,audit[key]))
audit.update(n=291,n6=289,views=3486,seeds=[3407,42,2025],numpy=np.__version__,pandas=pd.__version__)
frame.to_csv(root/'morphology_compounds.csv',index=False)
contrast=[]
for n,df in frame.groupby(frame.endpoint.str.endswith('_rho')):
    tab=df.pivot(index='compound',columns='endpoint',values=methods)
    assert not tab.isna().any().any()
    nn=len(tab)
    weights=np.random.default_rng(7843+nn).multinomial(nn,[1/nn]*nn,size=10000)/nn
    pts=tab.to_numpy().mean(axis=0)
    if args.gpu:
        b=(torch.tensor(weights,device='cuda')@torch.tensor(tab.to_numpy(),device='cuda')).cpu().numpy()
    else: b=weights@tab.to_numpy()
    for k in df.endpoint.unique():
        for a in methods:
            for c in ['absolute','Raw','EB','IMR','Agg-IMR']:
                if a==c:continue
                ai=tab.columns.get_loc((a,k))
                ci=tab.columns.get_loc((c,k)) if c!='absolute' else None
                v=pts[ai]-(pts[ci] if ci is not None else 0)
                lo,hi=np.quantile(b[:,ai]-(b[:,ci] if ci is not None else 0),[.025,.975])
                contrast.append([k,nn,a,c,v,lo,hi])
out=pd.DataFrame(contrast,columns=['endpoint','n','method','comparator','estimate','lo','hi'])
out.to_csv(root/'morphology_paired.csv',index=False)
(root/'audit.json').write_text(json.dumps(audit,indent=2))
print(out[(out.method=='ReCA')&out.comparator.isin(['Raw','EB'])&out.endpoint.isin(['Macro_r','Macro_RMSE','Macro_rho','direction','overlap'])].to_string(index=False))
