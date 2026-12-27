"""Attribute service deltas by flow and topology, retaining all cases."""
from pathlib import Path
import csv,json
import numpy as np
folder=Path('runs/v7check')
with (folder/'service_by_topology.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('nodes seed critical_ms_delta ordinary_ms_delta ahead_ms margin_ms critical_pp ordinary_pp'.split())
    for n in [60,80]:
        pairs=[]
        for t in range(140000,140032):
            a,b=[np.mean([[[row['service']/row['count'],100*row['ok']/row['count']] for row in json.loads((folder/f'50-50-{k}/{n}_{t}_{r}_fifo_50_2000.json').read_text())] for k in range(3)],0) for r in ('ahead','margin')]
            d=b-a
            w.writerow([n,t,*d[:,0],a[:,0].mean(),b[:,0].mean(),*d[:,1]])
            pairs.append([a[:,0].mean(),b[:,0].mean(),*d[:,0],*d[:,1]])
        x=np.array(pairs)
        loo=x.sum(0)-x
        pct=100*(loo[:,1]/loo[:,0]-1)
        print(n,x.mean(0),'loo',pct.min(),pct.max(),'medians',np.median(x[:,1]-x[:,0]),np.median(x[:,4]),'top3',sum(sorted(x[:,1]-x[:,0])[-3:])/sum(x[:,1]-x[:,0]))
