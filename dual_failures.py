"""Failure accounting using every original packet, split by traffic class."""
import csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np

def analyze(folder):
    spec=json.loads((folder/'protocol.json').read_text())
    groups=defaultdict(list)
    for c,p in spec['traffic']:
        for n in spec.get('nodes',[60,80]):
            for r,s in spec['arms']:
                for t in range(spec['start'],spec['start']+spec['count']):
                    channels=[]
                    for k in range(spec['reps']):
                        pair=json.loads((folder/f'{c}-{p}-{k}'/f'{n}_{t}_{r}_{s}_{p}_2000.json').read_text())
                        vectors=[]
                        for i,x in enumerate(pair,1):
                            assert (x['flow'],x['seed'],x['nodes'],x['route'],x['sched'])==(i,t,n,r,s)
                            num=x['count']
                            counters=[x[m] for m in ('ok','rejected','timeout','loss')]
                            extra=num-sum(counters)
                            assert extra>=0 and num==len(range(0 if i==1 else 10,2000,c if i==1 else p))
                            holds=x.get('holds',0) if i==2 else 0
                            assert 0<=holds<=num
                            vectors.append([100*v/num for v in counters+[extra]]+[x['service']/num,x['wait']/num,x['attempts']/num,100*holds/num])
                        channels.append(vectors)
                    groups[n,c,p,r,s].append(np.mean(channels,0))
    metrics=['ok','reject','timeout','link_loss','other','service_ms','wait_ms','attempts','held_pct']
    with (folder/'failures.csv').open('w') as f,(folder/'failure_differences.csv').open('w') as g:
        w,z=csv.writer(f),csv.writer(g)
        keys=['nodes','critical_period','normal_period','route','scheduler','flow']
        w.writerow(keys+metrics)
        z.writerow(keys+['ref']+[x+y for x in metrics for y in ('','_lo','_hi')])
        for (n,c,p,r,s),a in groups.items():
            x=np.stack(a)
            assert np.allclose(x[:,:,:5].sum(2),100.)
            for i,row in enumerate(x.mean(0),1):w.writerow([n,c,p,r,s,i,*row.round(4)])
            refs=[('ahead','fifo')] if s=='fifo' else [(r,q) for q in ('fifo','sustain','soft','quota')]
            for rr,ss in refs:
                if (r,s)==(rr,ss) or (n,c,p,rr,ss) not in groups:continue
                d=x-np.stack(groups[n,c,p,rr,ss])
                idx=np.random.default_rng(731).integers(len(x),size=(20000,len(x)))
                for j in (0,1):
                    lo,hi=np.percentile(d[:,j][idx].mean(1),[2.5,97.5],axis=0)
                    z.writerow([n,c,p,r,s,j+1,rr+'_'+ss,*np.stack([d[:,j].mean(0),lo,hi],1).round(4).ravel()])
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(Path(name))
