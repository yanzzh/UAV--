"""Compare by physical topology. Never combine duplicated cases."""
import csv,json,sys
from pathlib import Path
import numpy as np
from analyze_dual import read

def summarize(out,dev=False):
    data=read(out)
    if out.name=='rank_pressure':
        data.update({k:v for k,v in read(out.parent/'rank_hold').items() if k[1]=='rankmix'})
    if out.name=='rank_replay':
        for k,v in read(out.parent/'dual_learn_hold').items():
            if k[1] in ('cost','ahead') and k[2]=='fifo':
                data[k]=v
    if dev:
        for f,route in [('dual_v1','ahead'),('dual_learn_dev','cost')]:
            for k,v in read(out.parent/f).items():
                if k[1:]==(route,'fifo'):data[k]=v
    with (out/'rates.csv').open('w') as f,(out/'effects.csv').open('w') as g:
        w,z=csv.writer(f),csv.writer(g)
        w.writerow('nodes route sched n critical normal service wait1 wait2 timeout1 timeout2 loss1 loss2 reject1 reject2 per_success'.split())
        z.writerow('nodes route sched ref_route ref_sched n critical_pp lo hi normal_pp lo2 hi2 cost_pct cost_lo cost_hi reject1_pp reject2_pp wins ties losses'.split())
        for (n,r,s),v in sorted(data.items()):
            a=np.stack(list(v.values()))
            m=a.mean(0)
            w.writerow([n,r,s,len(v),*np.round(m,4),round(m[2]*200/max(m[0]+m[1],1.e-8),4)])
            refs=[('ahead','fifo'),('cost','fifo'),(r,'fifo'),(r,'reserve'),(r,'soft'),(r,'quota')]
            for rr,ss in dict.fromkeys(refs):
                ref=data.get((n,rr,ss))
                if ref is None or (r,s)==(rr,ss):continue
                keys=sorted(v.keys()&ref.keys())
                if not keys:continue
                x,y=(np.stack([p[k] for k in keys]) for p in (v,ref))
                d=x-y
                idx=np.random.default_rng(731).integers(len(d),size=(20000,len(d)))
                ci=np.percentile(d[idx,:2].mean(1),[2.5,97.5],axis=0)
                costs=100*(x[idx,2].mean(1)/y[idx,2].mean(1)-1)
                stats=[d[:,0].mean(),*ci[:,0],d[:,1].mean(),*ci[:,1],
                    100*(x[:,2].mean()/y[:,2].mean()-1),*np.percentile(costs,[2.5,97.5]),
                    *d[:,9:11].mean(0)]
                z.writerow([n,r,s,rr,ss,len(keys),*np.round(stats,4),
                            sum(d[:,0]>0),sum(d[:,0]==0),sum(d[:,0]<0)])

if __name__=='__main__':
    for name in sys.argv[1:]:
        out=Path(name)
        summarize(out,out.name=='rank_dev')
