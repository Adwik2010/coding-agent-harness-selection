"""Deterministic project folds. This module never reads any performance columns."""
from sources import fetch,sha,utc,save
import pandas as pd, numpy as np, hashlib
from pathlib import Path
def hashkey(x):return hashlib.sha256(('80213/'+str(x)).encode()).hexdigest()
def folds(g,k=6):
    s=pd.Series(g).value_counts()
    mass=np.zeros(min(k,len(s)),int)
    f={}
    for x,n in sorted(s.items(),key=lambda item:(-item[1],hashkey(item[0]))):
        j=int(mass.argmin())
        f[x]=j
        mass[j]+=n
    return np.array([f[x] for x in g])
def mapping():
    deep=pd.read_csv('evidence/deep_groups.csv').set_index('task').repo.to_dict()
    cats=pd.read_csv('evidence/replication_categories.csv').set_index('task_name').category.to_dict()
    return deep,cats
def label(s):
    return 'proxy-'+str(int(hashkey(s),16)%12).zfill(2)
def make():
    deep,cats=mapping()
    tasks={}
    hub=pd.read_csv(fetch('hub.csv.gz'),keep_default_na=False,usecols=['benchmark','task','model','harness','attempt','effort'])
    hub=hub[(hub.attempt!='') & (hub.effort!='low') & (~hub.model.str.startswith('ricursiveAI/'))]
    for bench,key,groups in [('deep-swe','deep',deep),('terminal-bench-2.1','hub_tb',cats)]:
        s=hub[hub.benchmark==bench]
        assert s.model.nunique()==6 and s.harness.nunique()==29
        n=s.groupby('task').size()
        tasks[key]={t:groups[t] for t in n.index if n[t]==6*29*3}
    t=pd.read_csv(fetch('tb.csv'),usecols=['task_name','paper_design']).query('paper_design')
    tasks['terminal']={k:cats[k] for k in set(t.task_name)}
    live=pd.read_csv(fetch('live.csv'),usecols=['task_id','harness_family','model_id'])
    tasks['live']={t:t.rsplit('-',1)[0] for t in live.task_id.unique()}
    pair=pd.read_csv(fetch('pair.csv'),usecols=['instance'])
    tasks['pair']={t:t.rsplit('-',1)[0] for t in pair.instance.unique()}
    for a,f in pd.read_parquet(fetch('ht.parquet'),columns=['study','task','benchmark']).query("study=='end-to-end'").groupby('benchmark'):
        tasks['ht_'+a]={t:(cats[t] if a=='tb2' else t.rsplit('-',1)[0] if a=='swe' else label(t)) for t in f.task.unique()}
    for a in ['greedy','recommended']:
        tasks[a]=pd.read_csv('../scores/units_'+a+'_complete.csv',usecols=['instance_id','repo']).set_index('instance_id').repo.to_dict()
    records=[]
    for key,D in tasks.items():
        ordered=sorted(D);g=[D[t] for t in ordered]
        for t,f in zip(ordered,folds(g,len(set(g)) if key in ['greedy','recommended'] else 6)):
            records.append([key,t,D[t],int(f)])
    table=pd.DataFrame(records,columns=['panel','task','group','fold'])
    table.to_csv('controls/folds.csv',index=False,lineterminator='\n')
    print(table.groupby('panel').agg(dict(task='size',group='nunique',fold='nunique')))
if __name__=='__main__':make()

