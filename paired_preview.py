"""Read-only preview. Require every arm and channel for both node counts."""
from pathlib import Path
import json,sys
import numpy as np

def preview(folder):
    meta=json.loads((folder/'protocol.json').read_text())
    for c,p in meta['traffic']:
        blocks=[]
        for t in range(meta['start'],meta['start']+meta['count']):
            block=[]
            try:
                for n in meta.get('nodes',[60,80]):
                    for r,s in meta['arms']:
                        for k in range(meta['reps']):
                            a,b=json.loads((folder/f'{c}-{p}-{k}'/f'{n}_{t}_{r}_{s}_{p}_2000.json').read_text())
                            block.append([100*x[m]/x['count'] for m in ('ok','rejected','timeout') for x in (a,b)]+[(a['service']+b['service'])/(a['count']+b['count'])])
            except FileNotFoundError:continue
            blocks.append(np.array(block).reshape(len(meta.get('nodes',[60,80])),-1,meta['reps'],7).mean(2))
        print(c,p,len(blocks),'topologies per density')
        if not blocks:continue
        print('n route sched delta1 delta2 reject1 reject2 timeout1 timeout2 cost_delta')
        for n,x in zip(meta.get('nodes',[60,80]),np.mean(blocks,0)):
            arms={tuple(k):v for k,v in zip(meta['arms'],x)}
            for (r,s),v in arms.items():
                base=arms['ahead' if s=='fifo' else r,'fifo']
                print(n,r,s,*np.round([*(v[:2]-base[:2]),*v[2:6],100*(v[-1]/base[-1]-1)],2))
if __name__=='__main__':preview(Path(sys.argv[1]))
