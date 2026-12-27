"""Run from repository root after python3 build_v12.py."""
import sys,fcntl,hashlib,json
from pathlib import Path
from v6 import jobs,ProcessPoolExecutor
from v6_stats import summarize
sys.path.insert(0,str(Path('runs/v12src').resolve()))
from run12 import simulate

def run(name,start,count,traffic,reps,arms):
    out=Path('runs')/name
    batch=list(jobs(name,start,count,traffic,reps,arms))
    files=['v12.py','build_v12.py','v6_stats.py',*json.loads(Path('runs/v6base/protocol.json').read_text())['sha256'],*map(str,Path('runs/v12src').glob('*.py'))]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)}
    manifest=out/'protocol.json'
    spec=json.dumps(dict(start=start,count=count,traffic=traffic,reps=reps,arms=arms,sha256=hashes),indent=2)
    if manifest.exists() and manifest.read_text()!=spec:raise RuntimeError('Version mismatch')
    manifest.write_text(spec)
    print(name,len(batch),flush=True)
    if name=='v12dev':
        # Reuse identical V8 control arms only on the matching development block.
        base=Path('runs/v9check')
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
    with ProcessPoolExecutor(1 if name=='v12dev' else 3) as pool:
        for i,_ in enumerate(pool.map(simulate,batch),1):
            if i%12==0:print(i,len(batch),flush=True)
    assert {o/f'{n}_{t}_{r}_{s}_{p}_{d}.json' for o,n,t,r,s,p,d,c,k in batch}==set(out.glob('*/*.json'))
    for f in out.glob('*/*.json'):
        a,b=json.loads(f.read_text())
        if a['sched'] not in ('rescue','relief','bypass','sustain'):continue
        assert sum(a['modes'].values())==a['attempts']+b['attempts']
        if a['sched']=='relief':assert all(x['rejected']*40<=x['count'] for x in (a,b))
        if a['sched'] not in ('relief','sustain'):assert not (a['rejected']+b['rejected']+a['modes'].get('quota',0))
        assert all(20*x['rejected']<=x['count'] for x in (a,b))
    summarize(out,reps)
    print(name,'complete',flush=True)

if __name__=='__main__':
    with open('runs/v12.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run('v12dev',143000,16,[(50,50)],2,[(r,'fifo') for r in ('ahead','budget','once','twice')]+[('budget',s) for s in ('quota','soft','sustain','rescue','bypass','relief')])
