"""Compare dual-flow GNN variants and queue policies, keeping evaluation batches separate."""
import argparse, csv, json
import numpy as np
from pathlib import Path
from analyze_dual import read


def compare(out, ref):
    data=read(out)
    if ref:
        for k,v in read(ref).items():
            if k[1:] in [('ahead','fifo'),('ahead','guard'),('ahead','edf')]:
                data[k]=v
    counts={}
    for f in out.glob('*.json'):
        a=json.loads(f.read_text())[0]
        key=(a['nodes'],a['route'],a['sched'])
        counts.setdefault(key,np.zeros(2))[:] += (a.get('changes',0),a.get('decisions',0))
    with (out/'comparisons.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('nodes route scheduler ref_route ref_sched n critical normal service wait_critical wait_normal rejected_critical rejected_normal change_pct critical_pp low_critical high_critical normal_pp low_normal high_normal cost_pct cost_low cost_high wins ties'.split())
        for (n,r,s),rows in sorted(data.items()):
            refs=[('ahead','fifo')]
            if s!='fifo' and r!='ahead':refs+=[(r,'fifo'),('ahead',s)]
            for rr,ss in refs:
                if (r,s)==(rr,ss) or (n,rr,ss) not in data:continue
                refrows=data[n,rr,ss]
                if not set(rows)<=set(refrows):continue
                keys=sorted(rows)
                x,b=[np.stack([v[k] for k in keys]) for v in (rows,refrows)]
                delta=x-b
                idx=np.random.default_rng(20261226).integers(len(keys),size=(20000,len(keys)))
                ci=np.percentile(delta[idx,:2].mean(1),[2.5,97.5],axis=0)
                cost=lambda a,b:100*(a.mean(-1)/b.mean(-1)-1)
                changes,total=counts.get((n,r,s),(0,0))
                vals=[*x.mean(0)[[0,1,2,3,4,9,10]],100*changes/max(total,1),
                    delta[:,0].mean(),*ci[:,0],delta[:,1].mean(),*ci[:,1],
                    cost(x[:,2],b[:,2]),*np.percentile(cost(x[idx,2],b[idx,2]),[2.5,97.5])]
                w.writerow([n,r,s,rr,ss,len(keys),*np.round(vals,4),sum(delta[:,0]>0),sum(delta[:,0]==0)])
                print(n,r,s,rr,ss,len(keys),*np.round(np.array(vals)[[0,1,2,7,8,9,10,11,14]],2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--ref',type=Path)
    a=p.parse_args()
    compare(a.out,a.ref)
