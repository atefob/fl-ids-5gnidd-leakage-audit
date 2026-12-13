import argparse, json, copy, hashlib, time
from sklearn.feature_selection import f_classif
from scipy.stats import ttest_rel
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, balanced_accuracy_score, average_precision_score, confusion_matrix
from scipy.stats import wilcoxon

def synthetic():
    r=np.random.default_rng(19); y=r.integers(0,3,600); x=r.normal(size=(600,6))+y[:,None]*0.7
    d=pd.DataFrame(x,columns=[f'x{i}' for i in range(6)]); d['Attack Type']=y.astype(str); d['Attack Tool']='tool'+d['Attack Type']; return d

def conflict_stats(hashes,y,classes):
    """Feature-hash groups and label conflicts (identical feature vectors with different labels)."""
    g=pd.DataFrame({'h':hashes,'y':y}); nl=g.groupby('h')['y'].nunique(); size=g.groupby('h').size()
    bad=set(nl.index[nl>1]); inbad=g.h.isin(bad).to_numpy()
    pairs={}
    for h,sub in g[inbad].groupby('h'):
        labs=tuple(sorted(np.unique(sub.y).tolist()))
        if len(labs)==2: pairs[labs]=pairs.get(labs,0)+len(sub)
    top=sorted(pairs.items(),key=lambda kv:-kv[1])[:10]
    return {'rows':int(len(y)),'unique_hashes':int(len(nl)),'duplicate_rows':int(len(y)-len(nl)),
            'conflicting_hashes':int(len(bad)),'rows_in_conflicting_hashes':int(inbad.sum()),
            'conflict_rows_by_class':np.bincount(y[inbad],minlength=len(classes)).tolist(),
            'top_conflict_pairs':[[list(map(int,k)),int(v)] for k,v in top],
            'largest_group_sizes':size.sort_values(ascending=False).head(10).astype(int).tolist()}

def dedup_index(hashes,y):
    g=pd.DataFrame({'h':hashes,'y':y,'i':np.arange(len(y))}); nl=g.groupby('h')['y'].transform('nunique')
    return np.sort(g[nl==1].drop_duplicates('h')['i'].to_numpy())

def make_split(y,groups,split,seed):
    """Returns train/validation/test row indices (approx. 70/15/15).
    group_shuffle: V4 behaviour (groups shuffled; row proportions and class priors drift).
    stratified_group: StratifiedGroupKFold on 20 folds -> 14/3/3 folds; groups stay intact, class priors approx. preserved.
    dedup: rows already unique per hash -> plain stratified split (no duplicate can cross partitions)."""
    ids=np.arange(len(y))
    if split=='group_shuffle':
        tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed).split(ids,y,groups)); v,t=next(GroupShuffleSplit(n_splits=1,test_size=.50,random_state=seed+1).split(rest,y[rest],groups[rest])); return tr,rest[v],rest[t]
    if split=='stratified_group':
        fold=np.empty(len(y),int)
        for f,(_,ix) in enumerate(StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=seed).split(ids,y,groups)): fold[ix]=f
        return ids[fold>=6],ids[(fold>=3)&(fold<6)],ids[fold<3]
    if split=='dedup':
        tr,rest=train_test_split(ids,test_size=.30,stratify=y,random_state=seed); va,te=train_test_split(rest,test_size=.50,stratify=y[rest],random_state=seed+1); return tr,va,te
    raise ValueError(split)

def prepare(d,seed,group=None,audit='clean',k=20,selector='mi',split='group_shuffle'):
    if d['Attack Type'].isna().any(): raise ValueError('Missing target labels')
    target='Attack Type'; y=LabelEncoder().fit_transform(d[target].astype(str)); classes=np.unique(y)
    # Unknown metadata deliberately excluded; schema requires inspection before final study.
    names={'label','attack tool','attack type','srcaddr','dstaddr','srcip','dstip','saddr','daddr','stime','ltime','starttime','endtime','timestamp','session','flow id','flowid','attack','id','index','seq','srcmac','dstmac','end time','start time','offset','srctcpbase','dsttcpbase','srcid','dstid','lasttime','flgs','trans','inode','saddr','daddr'}
    drop=[c for c in d if c.strip().lower() in names or c.lower().startswith('unnamed') or c==group]
    clean_x=d.drop(columns=drop).replace([np.inf,-np.inf],np.nan)
    if audit=='index':
        d=d.copy(); d['diagnostic_row_order']=np.arange(len(d))
    if audit=='tool': drop=[c for c in drop if c.strip().lower()!='attack tool']
    x=d.drop(columns=drop).replace([np.inf,-np.inf],np.nan)
    if x.shape[1]==0: raise ValueError('No candidate features')
    # Group identical feature rows even when labels conflict, preventing cross-split duplicates.
    hashes=pd.util.hash_pandas_object(clean_x,index=False).to_numpy()
    cstats=conflict_stats(hashes,y,classes)
    if split=='dedup' and audit!='random_split':
        # V5 (random_split audit keeps all duplicated rows so it measures duplicate leakage): one record per feature hash; hashes carrying >1 label are dropped (unresolvable label noise).
        keep=dedup_index(hashes,y); d=d.iloc[keep].reset_index(drop=True); x=x.iloc[keep].reset_index(drop=True); hashes=hashes[keep]; y=y[keep]
        if len(np.unique(y))!=len(classes): raise ValueError('Deduplication removed a class')
    groups=d[group].astype(str).to_numpy() if group else hashes
    ids=np.arange(len(d)); tr,va,te=make_split(y,groups,split,seed)
    if group and (set(hashes[tr])&set(hashes[va]) or set(hashes[tr])&set(hashes[te]) or set(hashes[va])&set(hashes[te])): raise ValueError('Duplicate features cross capture groups; reconcile groups before training')
    if audit=='random_split':
        tr,rest=train_test_split(ids,test_size=.30,stratify=y,random_state=seed); va,te=train_test_split(rest,test_size=.50,stratify=y[rest],random_state=seed+1)
    overlap=[len(np.intersect1d(hashes[i],hashes[j])) for i,j in [(tr,va),(tr,te),(va,te)]]
    if audit!='random_split' and any(overlap): raise ValueError('Duplicate feature hashes overlap across splits')
    for z in [tr,va,te]:
        if len(np.unique(y[z]))!=len(classes): raise ValueError('A split lacks classes; review group coverage')
    xt=x.iloc[tr]; numeric=[c for c in x if pd.api.types.is_numeric_dtype(x[c]) and xt[c].notna().any()]; cat=[c for c in x if c not in numeric and not pd.api.types.is_numeric_dtype(x[c]) and 0<xt[c].nunique()<=15]; del xt
    if not numeric and not cat: raise ValueError('No usable features')
    transforms=[]
    if numeric: transforms.append(('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric))
    if cat: transforms.append(('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat))
    pre=ColumnTransformer(transforms); fit_ids=np.concatenate([tr,va]) if audit=='global_preprocess' else tr; pre.fit(x.iloc[fit_ids]); a=pre.transform(x.iloc[tr]); b=pre.transform(x.iloc[va]); c=None; mask=np.array([False]*len(numeric)+[True]*(a.shape[1]-len(numeric)))
    # MI estimated on a train-only stratified subsample for tractability.
    sub=np.arange(len(tr)) if len(tr)<=30000 else train_test_split(np.arange(len(tr)),train_size=30000,stratify=y[tr],random_state=seed)[0]
    rank_x,rank_y=(np.concatenate([a,b]),np.concatenate([y[tr],y[va]])) if audit=='global_selection' else (a,y[tr]); sub=np.arange(len(rank_y)) if len(rank_y)<=30000 else train_test_split(np.arange(len(rank_y)),train_size=30000,stratify=rank_y,random_state=seed)[0]
    mi=mutual_info_classif(rank_x[sub],rank_y[sub],discrete_features=mask,random_state=seed) if selector=='mi' else f_classif(rank_x[sub],rank_y[sub])[0]; sel=np.argsort(-np.nan_to_num(mi,nan=-np.inf),kind='stable')[:k]
    out=[(torch.tensor(z[:,sel],dtype=torch.float32),torch.tensor(y[i],dtype=torch.long)) for z,i in [(a,tr),(b,va)]]
    if audit=='clean': out.append((torch.tensor(pre.transform(x.iloc[te])[:,sel],dtype=torch.float32),torch.tensor(y[te],dtype=torch.long)))
    meta={'split':split,'conflicts':cstats,'split_sizes':[len(tr),len(va),len(te)],'duplicate_hash_overlap':overlap,'removed':drop,'selected':pre.get_feature_names_out()[sel].tolist(),'duplicate_rows':int(pd.Series(hashes).duplicated().sum()),'group':group,'class_counts':np.bincount(y).tolist(),'class_names':sorted(d[target].astype(str).unique().tolist()),'split_class_counts':[np.bincount(y[z],minlength=len(classes)).tolist() for z in [tr,va,te]],'split_sha256':[hashlib.sha256(np.asarray(z,dtype=np.int64).tobytes()).hexdigest() for z in [tr,va,te]]}
    return out,meta

def partition(y,n,alpha,seed,scenario):
    r=np.random.default_rng(seed); y=np.asarray(y); parts=[[] for _ in range(n)]
    for cl in np.unique(y):
        ix=r.permutation(np.flatnonzero(y==cl)); p=r.dirichlet(np.full(n,alpha)) if scenario in ('label','mixed') else np.ones(n)/n
        if scenario in ('quantity','mixed'): p*=np.exp(np.linspace(-1.5,1.5,n)); p/=p.sum()
        for j,a in enumerate(np.split(ix,np.cumsum(r.multinomial(len(ix),p))[:-1])): parts[j].extend(a.tolist())
    # Empty clients are recorded and excluded from participation.
    assert sorted(sum(parts,[]))==list(range(len(y)))
    return parts


def evaluate(model,data,full=False):
    x,y=data; model.eval(); device=next(model.parameters()).device
    with torch.no_grad():
        probs=torch.cat([model(z.to(device)).softmax(1).cpu() for z in x.split(8192)]).numpy()
    y=y.numpy(); pred=probs.argmax(1); labels=np.arange(probs.shape[1]); cm=confusion_matrix(y,pred,labels=labels)
    result={'macro_f1':float(f1_score(y,pred,average='macro',labels=labels,zero_division=0)),'accuracy':float((pred==y).mean()),'balanced_accuracy':float(balanced_accuracy_score(y,pred))}
    if full:
        result.update(macro_average_precision=float(average_precision_score(np.eye(len(labels))[y],probs,average='macro')),per_class_f1=f1_score(y,pred,labels=labels,average=None,zero_division=0).tolist(),per_class_recall=(np.diag(cm)/np.maximum(cm.sum(1),1)).tolist(),confusion_matrix=cm.tolist())
    return result

def atomic(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)

def run_train(tr,va,parts,cfg,seed,device,test=None):
    torch.manual_seed(seed); np.random.seed(seed)
    x,y=tr; h1,h2=cfg['hidden']; n=int(y.max())+1
    model=nn.Sequential(nn.Linear(x.shape[1],h1),nn.ReLU(),nn.Linear(h1,h2),nn.ReLU(),nn.Linear(h2,n)).to(device)
    method=cfg['method']; mu=cfg['mu']; counts=torch.bincount(y,minlength=n).float(); weights=(counts.sum()/counts.clamp_min(1)).sqrt(); weights=(weights/weights.mean()).to(device) if cfg['weighted'] else None
    drift=np.zeros(len(parts)); seen=np.zeros(len(parts),bool); history=[]; comm=0; start=time.perf_counter()
    for t in range(cfg['rounds']):
        base={k:v.detach().clone() for k,v in model.state_dict().items()}; updates=[]; sizes=[]; ds=[]; mus=[]
        active=[j for j,ids in enumerate(parts) if len(ids)]
        if cfg.get("participation",1)<1:
            active=sorted(np.random.default_rng(seed+7919*t).choice(active,max(1,int(np.ceil(len(active)*cfg["participation"]))),replace=False))
        for j in active:
            ids=parts[j]
            if not len(ids): continue
            local=copy.deepcopy(model); local.train(); opt=(torch.optim.Adam(local.parameters(),lr=.001) if cfg['optimizer']=='adam' else torch.optim.SGD(local.parameters(),lr=.03))
            prox=0. if method in ('fedavg','centralized') else mu
            if method=='adaptive' and seen[j]: prox=float(np.clip(mu*(1+5*drift[j]),mu,1.))
            idx=torch.as_tensor(ids,dtype=torch.long); xx=x[idx].to(device); yy=y[idx].to(device);
            if cfg.get("scenario") in ("feature","mixed_feature"):
                shift=torch.tensor(np.random.default_rng(seed+3001+j).normal(0,.25,size=xx.shape[1]),dtype=xx.dtype,device=device); xx=xx+shift
            gen=torch.Generator().manual_seed(seed+100003*t+j)
            for _ in range(cfg['epochs']):
                for batch in torch.randperm(len(idx),generator=gen).split(256):
                    opt.zero_grad(); loss=nn.functional.cross_entropy(local(xx[batch]),yy[batch],weight=weights)
                    if prox: loss=loss+prox/2*sum((p-base[k]).square().sum() for k,p in local.named_parameters())
                    loss.backward(); opt.step()
            state={k:v.detach().clone() for k,v in local.state_dict().items()}; delta=sum((state[k]-base[k]).square().sum().item() for k in base)**.5; norm=sum(v.square().sum().item() for v in base.values())**.5
            drift[j]=delta/(norm+1e-12); seen[j]=True; ds.append(float(drift[j])); mus.append(prox); updates.append(state); sizes.append(len(ids)); comm+=0 if method=='centralized' else 2*sum(v.numel()*v.element_size() for v in state.values())
        model.load_state_dict({k:sum(u[k]*(s/sum(sizes)) for u,s in zip(updates,sizes)) for k in base})
        metrics=evaluate(model,va,full=(t+1 in (3,15,cfg['rounds'])))
        history.append({'round':t+1,**metrics,'mean_drift':float(np.mean(ds)),'mean_mu':float(np.mean(mus)),'comm_bytes':comm})
        if (t+1)%5==0 or t+1==cfg['rounds']: print('  round',t+1,'validation F1',round(metrics['macro_f1'],4),flush=True)
    final=evaluate(model,test,full=True) if test is not None else None
    return {'test':final,'history':history,'seconds':time.perf_counter()-start,'client_sizes':list(map(len,parts)),'client_class_counts':[torch.bincount(y[torch.as_tensor(ids,dtype=torch.long)],minlength=n).tolist() for ids in parts]}

# V4: frozen pilot configuration; tuning and confirmation are separate stages.
import sklearn, scipy, shutil, itertools
SCENARIOS={"moderate":(5,.5,"label",1.),"severe5":(5,.1,"label",1.),"severe10":(10,.1,"label",1.),"extreme20":(20,.05,"label",1.),"near_iid":(5,1.,"label",1.),"quantity":(5,.5,"quantity",1.),"feature":(5,.5,"feature",1.),"mixed":(5,.1,"mixed",1.),"partial":(10,.1,"label",.5)}
PRIMARY=["moderate","severe5","severe10"]
GRID=[.00001,.00003,.0001,.001,.003,.01,.03]  # V5.1: extended upward (V5.0 optimum sat at the 0.001 boundary for alpha=0.1)
METHODS=["fedavg","fedprox","adaptive"]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv'); p.add_argument('--out',required=True); p.add_argument('--phase',choices=['all','diagnose','tune','confirm','audit','aggregate'],default='tune'); p.add_argument('--scenario',choices=list(SCENARIOS),default='moderate'); p.add_argument('--tuning'); p.add_argument('--previous',default=''); p.add_argument('--inputs',nargs='*',default=[]); p.add_argument('--smoke',action='store_true'); p.add_argument('--split',choices=['group_shuffle','stratified_group','dedup'],default='dedup'); a=p.parse_args(); torch.set_num_threads(1)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.phase=='all':
        run_all(a,out); return
    if a.phase=='aggregate':
        aggregate(a.inputs,out); return
    cache=out/'checkpoints'; cache.mkdir(exist_ok=True)
    if a.previous:
        prior=Path(a.previous)/'checkpoints'
        if not prior.is_dir(): raise ValueError('Previous checkpoint directory missing')
        for f in prior.glob('*.json'):
            if not (cache/f.name).exists(): shutil.copy2(f,cache/f.name)
    if a.smoke: d=synthetic(); digest='synthetic'; device='cpu'; rounds=2; tune_seeds=[201,202]; final_seeds=[301,302]; grid=GRID[:2]
    else:
        if not a.csv or (a.phase!='diagnose' and not torch.cuda.is_available()): raise RuntimeError('Attach Combined.csv and enable GPU')
        with open(a.csv,'rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!='fa36f80859585f474504ca69eb951a079b35145537976c86b00aae3aab46ee59': raise ValueError('Dataset differs from V3; review before continuing')
        d=pd.read_csv(a.csv,low_memory=False); device='cuda' if torch.cuda.is_available() else 'cpu'; rounds=15; tune_seeds=[201,202,203]; final_seeds=list(range(401,411)); grid=GRID
        if len(d)!=1215890 or d['Attack Type'].nunique()!=9: raise ValueError('Unexpected dataset')
    manifest=dict(split=a.split,dataset_sha256=digest,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),split_seed=2026,synthetic=a.smoke,rounds=rounds,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None)
    atomic(out/'manifest.json',manifest)
    if a.phase=='diagnose':
        diagnose(d,out); return
    default=dict(selector='anova',features=30,hidden=[128,64],optimizer='adam',weighted=False,method='fedavg',mu=0.,alpha=.5,clients=5,rounds=rounds,epochs=2,audit='clean',scenario='label',participation=1.)
    records=[]; prepared={}
    def execute(stage,seed,test=False,**kw):
        cfg={**default,**kw}; key=hashlib.sha256(json.dumps([manifest,cfg,seed,test],sort_keys=True).encode()).hexdigest(); path=cache/(key+'.json')
        if path.exists(): r=json.loads(path.read_text()); print('Restored',stage,seed,flush=True)
        else:
            audit=cfg['audit']
            if audit not in prepared:
                prepared.clear(); prepared[audit]=prepare(d,2026,None,audit,30,'anova',a.split)
            data,meta=prepared[audit]; tr,va=data[:2]; te=data[2] if test else None
            parts=[list(range(len(tr[1])))] if cfg['method']=='centralized' else partition(tr[1],cfg['clients'],cfg['alpha'],seed,cfg['scenario'])
            print(stage,seed,cfg,flush=True)
            r=dict(config=cfg,seed=seed,audit=meta,**run_train(tr,va,parts,cfg,seed,device,te)); atomic(path,r)
        records.append(dict(stage=stage,record=r)); return r['history'][-1]['macro_f1']
    if a.phase=='tune':
        rows=[]; chosen={}
        for alpha in [.5,.1]:
            for method in METHODS[1:]:
                vals={mu:float(np.mean([execute('tune',seed,method=method,mu=mu,alpha=alpha) for seed in tune_seeds])) for mu in grid}
                best=max(vals,key=vals.get); chosen[f'{alpha}:{method}']=best
                rows.extend(dict(alpha=alpha,method=method,mu=mu,validation_f1=v,selected=mu==best) for mu,v in vals.items())
        atomic(out/'frozen_tuning.json',dict(manifest=manifest,chosen=chosen,tune_seeds=tune_seeds,grid=grid)); pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False)
    elif a.phase=='confirm':
        if not a.tuning: raise ValueError('Provide frozen_tuning.json from tune stage')
        frozen=json.loads(Path(a.tuning).read_text()); assert frozen['manifest']==manifest, 'Tuning provenance mismatch (code, data or environment)'
        assert frozen['grid']==grid and frozen['tune_seeds']==tune_seeds
        atomic(out/'frozen_tuning.json',frozen); k,alpha,scenario,part=SCENARIOS[a.scenario]; bucket=.1 if alpha<=.1 else .5
        for seed in final_seeds:
            for method in METHODS:
                mu=0. if method=='fedavg' else frozen['chosen'][f'{bucket}:{method}']
                execute(a.scenario,seed,True,method=method,mu=mu,clients=k,alpha=alpha,scenario=scenario,participation=part)
            if a.scenario=='moderate': execute('centralized',seed,True,method='centralized')
    else:
        for mode in ['clean','tool','index','global_preprocess','global_selection','random_split']:
            for seed in tune_seeds: execute('audit_'+mode,seed,audit=mode)
    atomic(out/'results.json',dict(manifest=manifest,phase=a.phase,scenario=a.scenario,runs=records)); export(records,out)
    print('COMPLETE',a.phase,len(records),'runs',flush=True)

def run_all(a,base):
    """One command for the whole study: tune -> confirm (3 scenarios) -> audit -> aggregate -> zip.
    Each phase runs as its own process (same code as running the phases one by one).
    Resume: pass --previous <folder of an earlier 'all' output>; finished runs are restored from checkpoints."""
    import subprocess, sys
    t0=time.time(); py=sys.executable; me=str(Path(__file__).resolve())
    common=(['--csv',a.csv] if a.csv else [])+(['--smoke'] if a.smoke else [])+['--split',a.split]
    def step(name,*args):
        out=base/name; cmd=[py,me,'--out',str(out),*args]
        prev=Path(a.previous)/name if a.previous else None
        if prev is not None and (prev/'checkpoints').is_dir(): cmd+=['--previous',str(prev)]
        print(f"\n{'='*70}\n>>> {name}  ({(time.time()-t0)/60:.1f} min elapsed)\n{'='*70}",flush=True)
        subprocess.run(cmd,check=True); return out
    tune=step('v5_tune','--phase','tune',*common)
    frozen=str(tune/'frozen_tuning.json'); outs=[]
    for sc in PRIMARY:
        outs.append(step('v5_'+sc,'--phase','confirm','--scenario',sc,'--tuning',frozen,*common))
    step('v5_audit','--phase','audit',*common)
    print(f"\n>>> aggregate",flush=True)
    subprocess.run([py,me,'--phase','aggregate','--out',str(base/'v5_final'),'--inputs',*[str(o/'results.json') for o in outs]],check=True)
    import tempfile
    (base/'v5_results.zip').unlink(missing_ok=True)
    z=shutil.make_archive(str(Path(tempfile.mkdtemp())/'v5_results'),'zip',root_dir=str(base)); z=shutil.move(z,str(base/'v5_results.zip'))
    print(f"\nALL DONE in {(time.time()-t0)/60:.1f} min -> {z}",flush=True)

def diagnose(d,out):
    """CPU-only, no training: label-conflict report and class counts per split for every split mode."""
    rep={}
    for mode in ['group_shuffle','stratified_group','dedup']:
        _,meta=prepare(d,2026,None,'clean',30,'anova',mode)
        rep[mode]={k:meta[k] for k in ['split_sizes','split_class_counts','class_names','conflicts','selected']}
        n=sum(meta['split_sizes']); cc=np.array(meta['split_class_counts'],float); pri=cc/cc.sum(1,keepdims=True)
        rep[mode]['row_share_%']=[round(100*s/n,2) for s in meta['split_sizes']]
        rep[mode]['max_prior_gap_pp']=float(np.round(100*np.abs(pri-cc.sum(0)/cc.sum()).max(),2))
        print(f"\n== {mode}: rows {meta['split_sizes']} ({rep[mode]['row_share_%']}%), max class-prior gap {rep[mode]['max_prior_gap_pp']} pp",flush=True)
        print(pd.DataFrame(meta['split_class_counts'],index=['train','val','test'],columns=meta['class_names']).T.to_string(),flush=True)
    c=rep['group_shuffle']['conflicts']; names=rep['group_shuffle']['class_names']
    print('\n== Label conflicts:',{k:c[k] for k in ['rows','unique_hashes','duplicate_rows','conflicting_hashes','rows_in_conflicting_hashes']})
    print('   conflict rows by class:',dict(zip(names,c['conflict_rows_by_class'])))
    print('   top pairs:',[(names[a]+'/'+names[b],n) for (a,b),n in c['top_conflict_pairs']])
    print('   largest hash groups:',c['largest_group_sizes'])
    atomic(out/'split_diagnostics.json',rep)

def export(records,out):
    rows=[]; pc=[]; hist=[]
    for item in records:
        r=item['record']; c=r['config']; meta=r['audit']; metrics=r['test'] or r['history'][-1]; common=dict(stage=item['stage'],seed=r['seed'],**c,evaluation='test' if r['test'] is not None else 'validation')
        rows.append({**common,**{k:v for k,v in metrics.items() if not isinstance(v,list)},'seconds':r['seconds'],'comm_bytes':r['history'][-1]['comm_bytes'],'mean_drift':r['history'][-1]['mean_drift'],'overlap':sum(meta['duplicate_hash_overlap'])})
        for h in r['history']: hist.append({**common,**{k:v for k,v in h.items() if not isinstance(v,list)}})
        for cl,f,rec in zip(meta['class_names'],metrics['per_class_f1'],metrics['per_class_recall']): pc.append({**common,'class':cl,'f1':f,'recall':rec})
    for name,data in [('summary',rows),('history',hist),('per_class',pc)]: pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    cms={}
    for item in records:
        r=item['record']; m=r['test'] or {}
        if 'confusion_matrix' in m: cms.setdefault((item['stage'],r['config']['method']),[]).append(np.array(m['confusion_matrix']))
    cm_rows=[]
    for (st,me),L in cms.items():
        names=records[0]['record']['audit']['class_names']; M=np.mean(L,0)
        for i,t in enumerate(names):
            cm_rows.append(dict(stage=st,method=me,true=t,**{p:float(M[i,j]) for j,p in enumerate(names)}))
    if cm_rows: pd.DataFrame(cm_rows).to_csv(out/'confusion_mean.csv',index=False)

def aggregate(inputs,out):
    if not inputs: raise ValueError('Supply confirmation results.json paths')
    records=[]; manifests=[]; frozen=[]
    for path in inputs:
        path=Path(path); r=json.loads(path.read_text()); assert r['phase']=='confirm'; records.extend(r['runs']); manifests.append(r['manifest']); frozen.append(json.loads((path.parent/'frozen_tuning.json').read_text()))
    assert all(m==manifests[0] for m in manifests) and all(f==frozen[0] for f in frozen), 'Incompatible runs'
    keys=[(i['stage'],i['record']['seed'],i['record']['config']['method']) for i in records]; assert len(set(keys))==len(keys),'Duplicate runs'
    export(records,out); df=pd.read_csv(out/'summary.csv'); rows=[]; rng=np.random.default_rng(44)
    expected=[301,302] if manifests[0]['synthetic'] else list(range(401,411))
    for stage in sorted(set(df.stage)-{'centralized'}):
        sub=df[df.stage==stage].pivot(index='seed',columns='method',values='macro_f1'); assert list(sub.index)==expected and not sub.isna().any().any()
        for method in METHODS[1:]:
            delta=(sub[method]-sub.fedavg).to_numpy(); boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1); p=1. if np.all(delta==0) else float(wilcoxon(delta).pvalue)
            rows.append(dict(stage=stage,method=method,n=len(delta),mean_delta=delta.mean(),sd_delta=delta.std(ddof=1),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),p=p,primary=stage in PRIMARY))
    stats=pd.DataFrame(rows); stats['holm_primary']=np.nan
    primary=stats[stats.primary]; assert set(primary.stage)==set(PRIMARY) and len(primary)==6,'Need all three primary scenarios for Holm family'
    order=primary.p.sort_values().index; stats.loc[order,'holm_primary']=np.minimum(1,np.maximum.accumulate(stats.loc[order,'p'].to_numpy()*np.arange(len(order),0,-1)))
    stats.to_csv(out/'paired_statistics.csv',index=False); atomic(out/'results.json',dict(manifest=manifests[0],runs=records)); print(stats.to_string(index=False))
if __name__=='__main__': main()
