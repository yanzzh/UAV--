"""Run V14 development diagnostics. Interleave paper and high-load blocks."""
from pathlib import Path
import fcntl,json,hashlib,sys,time,subprocess
from v6 import jobs
sys.path.insert(0,str(Path('runs/v14src').resolve()))
from run14 import simulate
from v6_stats import summarize
from dual_failures import analyze
controls=[('ahead','fifo')]+[('budget',q) for q in ('fifo','soft','sustain','quota','rescue')]
paper=controls+[(r,'fifo') for r in ('rank','nores','nospeed','nomsg','norank','noaux','priced')]+[('budget',s) for s in ('edf','strict','switchsoft','caponly','fitcap','fit','window')]
load=controls+[(r,'fifo') for r in ('focus','priced','focusprice')]+[('budget',s) for s in ('caponly','switchsoft','window','fitcap','fit')]
def prepare(name,ns,traffic,arms):
    root=Path('runs')/name
    base=Path('runs/v8check' if name=='v14paper' else 'runs/v8load')
    batch=[j for j in jobs(name,142000,16,traffic,2,arms) if j[1] in ns]
    files=['train_ablate14.py','build_v14.py','v14.py','v6_stats.py','runs/ablate14/train_protocol.json',*json.loads((base/'protocol.json').read_text())['sha256'],*map(str,Path('runs/v14src').glob('*.py')),*map(str,Path('runs/ablate14').glob('*.pt'))]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)}
    spec=json.dumps(dict(start=142000,count=16,nodes=ns,traffic=traffic,reps=2,arms=arms,sha256=hashes),indent=2)
    path=root/'protocol.json'
    if path.exists() and path.read_text()!=spec:raise RuntimeError('protocol changed')
    path.write_text(spec)
    for o,n,t,r,s,p,d,c,k in batch:
        if (r,s) not in controls:continue
        f=o/f'{n}_{t}_{r}_{s}_{p}_{d}.json'
        source=base/o.name/f.name
        assert all(x['channel']==k and x['critical_period']==c for x in json.loads(source.read_text()))
        if not f.exists():
            tmp=f.with_suffix('.tmp')
            tmp.write_bytes(source.read_bytes())
            tmp.replace(f)
        assert f.read_bytes()==source.read_bytes()
    return batch

def run():
    for _ in range(240):
        if 'training complete' in Path('runs/train_ablate14.log').read_text():break
        time.sleep(10)
    else:raise RuntimeError('Inspect training log')
    assert len(list(Path('runs/ablate14').glob('*.pt')))==16
    panels=[prepare('v14paper',[60,80],[(50,50)],paper),prepare('v14load',[60],[(50,25),(25,50)],load)]
    for seed in range(142000,142016):
        for items in panels:
            for j in items:
                if j[2]==seed:
                    simulate(j)
            print(items[0][0].parent.name,seed,'complete',flush=True)
        if seed in (142003,142007,142011):
            subprocess.run([sys.executable,'v14_report.py'],check=True)
    for items in panels:
        folder=items[0][0].parent
        assert len(list(folder.glob('*/*.json')))==len(items)
        summarize(folder,2)
        analyze(folder)
    subprocess.run([sys.executable,'v14_report.py'],check=True)
    print('V14 complete',flush=True)
if __name__=='__main__':
    with open('runs/v14.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
