"""Run resumable paired development blocks. Each directory has one traffic configuration and channel replicate."""
from run_dual import simulate, Path, ProcessPoolExecutor
import numpy as np
import sys

def jobs(folder,start,count,traffic,reps,arms):
    assert 100000<=start<start+count<=200000
    for seed in range(start,start+count):
        for c,p in traffic:
            for n in (60,80):
                for rep in range(reps):
                    channel=int(np.random.SeedSequence([seed,n,rep,606]).generate_state(1)[0])
                    out=Path('runs')/folder/f'{c}-{p}-{rep}'
                    out.mkdir(exist_ok=True,parents=True)
                    for r,q in arms:
                        yield out,n,seed,r,q,p,2000,c,channel

def execute(batch):
    items=list(batch)
    with ProcessPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(simulate,items),1):
            if i%10==0 or i==len(items): print(i,len(items),flush=True)

pilot=[(r,'fifo') for r in ['ahead','rankmix','frugal','bound','tight']]
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        execute(jobs('v6screen',137000,12,[(50,50)],1,pilot))
    if sys.argv[1]=='refine':
        execute(jobs('v6screen',137000,12,[(50,50)],1,[('split','fifo'),('price','fifo')]))
    if sys.argv[1]=='margin':
        execute(jobs('v6screen',137000,12,[(50,50)],1,[('margin','fifo'),('economy','fifo')]))
