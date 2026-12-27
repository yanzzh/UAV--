"""Pair comparisons by topology. Report percent on time and ms/original."""
import numpy as np
import json,csv,sys
from pathlib import Path

def read(out):
    data={}
    for f in out.glob('*.json'):
        rows=json.loads(f.read_text())
        r=rows[0]
        assert rows[1]['flow']==2 and r['flow']==1
        key=(r['nodes'],r['route'],r['sched'])
        pair=(r['seed'],r['period'],r['duration'])
        series=data.setdefault(key,{})
        assert pair not in series
        series[pair]=np.array([100*x['ok']/x['count'] for x in rows]+
            [sum(x['service'] for x in rows)/sum(x['count'] for x in rows)]+
            [x['wait']/x['count'] for x in rows]+
            [100*x['timeout']/x['count'] for x in rows]+
            [100*x['loss']/x['count'] for x in rows]+
            [100*x.get('rejected',0)/x['count'] for x in rows])
    for n,s in sorted({(n,s) for n,_,s in data}):
        for prefix in ('tp','mix'):
            group=[data.get((n,prefix+str(i),s),{}) for i in range(42,46)]
            common=set.intersection(*(set(x) for x in group))
            if common:
                data[n,prefix.upper(),s]={k:np.mean([x[k] for x in group],axis=0) for k in common}
    return data

def report(out):
    data=read(out)
    with (out/'means.csv').open('w') as f, (out/'paired.csv').open('w') as g:
        w,z=csv.writer(f),csv.writer(g)
        w.writerow('nodes route sched n critical normal service wait1 wait2 timeout1 timeout2 loss1 loss2 reject1 reject2 ms_per_ontime'.split())
        z.writerow('nodes route sched ref_route ref_sched n critical critical_lo critical_hi normal normal_lo normal_hi service_pct wins ties'.split())
        for (n,r,s),a in sorted(data.items()):
            if len({(period,duration) for seed,period,duration in a})!=1:
                raise ValueError('Analyze each traffic regime in its own directory.')
            mean=np.mean(list(a.values()),axis=0)
            _,period,duration=next(iter(a))
            counts=[len(range(0,duration,50)),len(range(10,duration,period))]
            rate=np.average(mean[:2],weights=counts)/100
            row=[n,r,s,len(a),*np.round(mean,3),round(mean[2]/rate,3) if rate else None]
            w.writerow(row)
            print(*row)
            refs={(name,s) for name in ['speed_max','load_aware_deadline','TP','aware','twohop_budget','ahead']}
            refs.update([(r,'fifo'),(r,'edf')])
            for rr,ss in sorted(refs):
                b=data.get((n,rr,ss),{})
                keys=sorted(a.keys()&b.keys())
                if not keys or (r,s)==(rr,ss):continue
                x,y=[np.stack([v[k] for k in keys]) for v in (a,b)]
                d=x-y
                idx=np.random.default_rng(42).integers(len(d),size=(10000,len(d)))
                ci=np.percentile(d[idx,:2].mean(1),[2.5,97.5],axis=0)
                z.writerow([n,r,s,rr,ss,len(keys),*np.round([d[:,0].mean(),*ci[:,0],d[:,1].mean(),*ci[:,1],
                    100*(x[:,2].mean()/y[:,2].mean()-1)],3),sum(d[:,0]>0),sum(d[:,0]==0)])
if __name__=='__main__':
    report(Path(sys.argv[1]))
