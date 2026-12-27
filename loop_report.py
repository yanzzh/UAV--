"""Compare loop airtime without double counting retransmission attempts."""
import json,csv
from pathlib import Path
import numpy as np

def write(folder):
    spec=json.loads((folder/'protocol.json').read_text())
    with (folder/'loops.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('nodes route flow n on_time_pct max_hops_pct timeout_pct link_loss_pct repeated_edges repeated_ms service_ms'.split())
        for n in [60,80]:
            for r in ['budget','memory','escape']:
                samples=[]
                for t in range(spec['start'],spec['start']+spec['count']):
                    reps=[]
                    for k in range(spec['reps']):
                        name=f'50-50-{k}/{n}_{t}_{r}_fifo_50_2000.json'
                        pair=json.loads((folder/name).read_text())
                        if r=='budget':
                            ref=json.loads((Path('runs/v8check')/name).read_text())
                            for row,old in zip(pair,ref):
                                assert all(row[key]==value for key,value in old.items())
                        for x in pair:
                            assert sum(x[m] for m in ['ok','max_hops','timeout','loss'])==x['count']
                            assert 0<=x['repeated_ms']<=x['service']
                        reps.append([[100*x[m]/x['count'] for m in ['ok','max_hops','timeout','loss']]+[x[m]/x['count'] for m in ['repeated','repeated_ms','service']] for x in pair])
                    samples.append(np.mean(reps,0))
                for i,v in enumerate(np.mean(samples,0),1):
                    w.writerow([n,r,i,len(samples),*v.round(4)])
if __name__=='__main__':write(Path('runs/v11dev'))
