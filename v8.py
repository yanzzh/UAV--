"""Run from repository root after python3 build_v8.py."""
import sys,fcntl,hashlib,json
from pathlib import Path
from v6 import jobs,ProcessPoolExecutor
from v6_stats import summarize
sys.path.insert(0,str(Path('runs/v8src').resolve()))
from run8 import simulate

def run(name,start,count,traffic,reps,arms):
    out=Path('runs')/name
    batch=list(jobs(name,start,count,traffic,reps,arms))
    files=['v8.py','build_v8.py','v6_stats.py',*json.loads(Path('runs/v6base/protocol.json').read_text())['sha256'],*map(str,Path('runs/v8src').glob('*.py'))]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)}
    manifest=out/'protocol.json'
    spec=json.dumps(dict(start=start,count=count,traffic=traffic,reps=reps,arms=arms,sha256=hashes),indent=2)
    if manifest.exists() and manifest.read_text()!=spec:raise RuntimeError('Version mismatch')
    manifest.write_text(spec)
    print(name,len(batch),flush=True)
    with ProcessPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(simulate,batch),1):
            if i%12==0:print(i,len(batch),flush=True)
    assert {o/f'{n}_{t}_{r}_{s}_{p}_{d}.json' for o,n,t,r,s,p,d,c,k in batch}==set(out.glob('*/*.json'))
    for f in [*out.glob('*/*_sustain_*.json'),*out.glob('*/*_rescue_*.json')]:
        a,b=json.loads(f.read_text())
        assert sum(a['modes'].values())==a['attempts']+b['attempts']
        if a['sched']=='rescue':assert not (a['rejected']+b['rejected']+a['modes'].get('quota',0))
        assert all(20*x['rejected']<=x['count'] for x in (a,b))
    summarize(out,reps)
    print(name,'complete',flush=True)

if __name__=='__main__':
    with open('runs/v8.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run('v8dev',141000,20,[(50,50)],2,[(r,'fifo') for r in ('ahead','margin','price','budget','horizon')]+[('margin',s) for s in ('quota','soft','sustain','rescue')])
