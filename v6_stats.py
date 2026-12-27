"""Average replicates first, then bootstrap paired topologies."""
from pathlib import Path
import csv,json,sys
import numpy as np
from collections import defaultdict

def summarize(folder,reps):
    groups=defaultdict(dict)
    for path in folder.glob('*/*.json'):
        c,p,k=map(int,path.parent.name.split('-'))
        a,b=json.loads(path.read_text())
        n,r,s,t=(a[i] for i in ('nodes','route','sched','seed'))
        channel=int(np.random.SeedSequence([t,n,k,606]).generate_state(1)[0])
        for i,row in enumerate((a,b),1):
            assert (row['flow'],row['channel'],row['period'],row['critical_period'],row['duration'])==(i,channel,p,c,2000)
            assert row['count']==len(range(0 if i==1 else 10,2000,c if i==1 else p))
            assert row['ok']+row['rejected']+row['loss']+row['timeout']<=row['count']
        g=groups[n,c,p,r,s]
        assert (t,k) not in g and 0<=k<reps
        count=a['count']+b['count']
        ms=a['service']+b['service']
        modes=a['modes']
        if s=='switch': assert sum(modes.values())==a['attempts']+b['attempts']
        g[t,k]=np.array([100*a['ok']/a['count'],100*b['ok']/b['count'],ms/count,
            100*a['rejected']/a['count'],100*b['rejected']/b['count'],
            100*a['timeout']/a['count'],100*b['timeout']/b['count'],
            (a['ok']+b['ok'])/count,*[100*modes.get(x,0)/max(1,sum(modes.values())) for x in ('fifo','soft','quota')]])
    means={}
    for key,g in groups.items():
        means[key]={t:np.mean([g[t,k] for k in range(reps)],0) for t in {t for t,k in g}
                     if all((t,k) in g for k in range(reps))}
    with (folder/'rates.csv').open('w') as f,(folder/'effects.csv').open('w') as h:
        w,z=csv.writer(f),csv.writer(h)
        w.writerow('nodes critical_period normal_period route sched n reps critical normal ms reject1 reject2 timeout1 timeout2 ok_fraction fifo_pct soft_pct quota_pct ms_success'.split())
        z.writerow('nodes critical_period normal_period route sched ref n reps critical_pp lo hi normal_pp lo2 hi2 cost_pct cost_lo cost_hi reject1_pp reject2_pp win tie loss'.split())
        for key,g in sorted(means.items()):
            n,c,p,r,s=key
            if not g:continue
            m=np.mean(list(g.values()),0)
            w.writerow([*key,len(g),reps,*m.round(4),round(m[2]/m[7],4) if m[7] else ''])
            refs=[('ahead','fifo')] if s=='fifo' else [(r,'fifo'),(r,'quota')]
            for rr,ss in refs:
                if (r,s)==(rr,ss):continue
                ref=means.get((n,c,p,rr,ss),{})
                ids=sorted(ref.keys()&g.keys())
                if not ids:continue
                x,y=[np.stack([u[t] for t in ids]) for u in (g,ref)]
                d=x-y
                idx=np.random.default_rng(731).integers(len(ids),size=(20000,len(ids)))
                ci=np.percentile(d[idx,:2].mean(1),[2.5,97.5],axis=0)
                costs=100*(x[idx,2].mean(1)/y[idx,2].mean(1)-1)
                vals=[d[:,0].mean(),*ci[:,0],d[:,1].mean(),*ci[:,1],100*(x[:,2].mean()/y[:,2].mean()-1),
                      *np.percentile(costs,[2.5,97.5]),*d[:,3:5].mean(0)]
                z.writerow([*key,rr+'_'+ss,len(ids),reps,*np.round(vals,3),sum(d[:,0]>0),sum(d[:,0]==0),sum(d[:,0]<0)])
if __name__=='__main__':
    summarize(Path(sys.argv[1]),int(sys.argv[2]))
