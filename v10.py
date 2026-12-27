"""Run from repository root after python3 build_v10.py."""
import sys,fcntl,hashlib,json
from pathlib import Path
from v6 import jobs,ProcessPoolExecutor
from v6_stats import summarize
sys.path.insert(0,str(Path('runs/v10src').resolve()))
from run10 import simulate

def run(name,start,count,traffic,reps,arms):
    out=Path('runs')/name
    batch=list(jobs(name,start,count,traffic,reps,arms))
    files=['v10.py','build_v10.py','v6_stats.py',*json.loads(Path('runs/v6base/protocol.json').read_text())['sha256'],*map(str,Path('runs/v10src').glob('*.py'))]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)}
    manifest=out/'protocol.json'
    spec=json.dumps(dict(start=start,count=count,traffic=traffic,reps=reps,arms=arms,sha256=hashes),indent=2)
    if manifest.exists() and manifest.read_text()!=spec:raise RuntimeError('Version mismatch')
    manifest.write_text(spec)
    print(name,len(batch),flush=True)
    if name=='v10dev':
        # Reuse identical V8 control arms only on the matching development block.
        base=Path('runs/v8check')
        old=json.loads((base/'protocol.json').read_text())
        assert start==old['start'] and count<=old['count'] and reps<=old['reps'] and traffic==list(map(tuple,old['traffic']))
        for o,n,t,r,s,p,d,c,k in batch:
            if [r,s] in old['arms']:
                f=o/f'{n}_{t}_{r}_{s}_{p}_{d}.json'
                cached=base/o.name/f.name
                if not f.exists() and cached.exists():
                    data=json.loads(cached.read_text())
                    assert all(x['channel']==k for x in data)
                    tmp=f.with_suffix('.tmp')
                    tmp.write_bytes(cached.read_bytes())
                    tmp.replace(f)
    with ProcessPoolExecutor(1 if name=='v10dev' else 3) as pool:
        for i,_ in enumerate(pool.map(simulate,batch),1):
            if i%12==0:print(i,len(batch),flush=True)
    assert {o/f'{n}_{t}_{r}_{s}_{p}_{d}.json' for o,n,t,r,s,p,d,c,k in batch}==set(out.glob('*/*.json'))
    for f in out.glob('*/*.json'):
        a,b=json.loads(f.read_text())
        if a['sched'] not in ('rescue','meter','stagger','sustain'):continue
        assert sum(a['modes'].values())==a['attempts']+b['attempts']
        if a['sched']=='meter':assert all(x['rejected']*40<=x['count'] for x in (a,b))
        if a['sched'] not in ('meter','sustain'):assert not (a['rejected']+b['rejected']+a['modes'].get('quota',0))
        assert all(20*x['rejected']<=x['count'] for x in (a,b))
    summarize(out,reps)
    print(name,'complete',flush=True)

if __name__=='__main__':
    with open('runs/v10.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run('v10dev',142000,12,[(50,50)],2,[(r,'fifo') for r in ('ahead','budget','hybrid','terminal')]+[('budget',s) for s in ('quota','soft','sustain','rescue','stagger','meter')])
