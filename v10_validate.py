"""Freeze on V8 follow-up data, then validate on independent development seeds."""
from v10 import run,Path,fcntl,json
import csv,subprocess,sys

def score_routes(rows):
    scores={}
    for r in ['budget','hybrid','terminal']:
        group=[a for a in rows if a['route']==r and a['sched']=='fifo']
        assert sorted(int(a['nodes']) for a in group)==[60,80]
        assert all(int(a['n'])==12 and int(a['reps'])==2 for a in group)
        deficits=[]; safety=[]
        for a in group:
            k,lo,b,c=map(float,[a['critical_pp'],a['lo'],a['normal_pp'],a['cost_pct']])
            deficits.append(max(0,3-k)+max(0,.001-lo)+max(0,-2-b)+max(0,c-5))
            safety.append(max(0,c-3)+max(0,-b))
        scores[r]=[max(deficits),sum(deficits),max(safety),-min(float(a['critical_pp']) for a in group)]
    return scores

def score_schedules(rows):
    scores={}
    for q in ['stagger','meter','rescue']:
        group=[a for a in rows if a['sched']==q and a['reference']=='budget_sustain']
        assert sorted(int(a['nodes']) for a in group)==[60,80]
        penalties=[]
        for a in group:
            k,b,r1,r2,t1,t2,c=[float(a[m]) for m in ['critical','normal','reject1','reject2','timeout1','timeout2','cost']]
            penalties.append(sum(max(0,v) for v in (-k,-b,r1,r2,t1,t2,c-1)))
        scores[q]=[max(penalties),sum(penalties),sum(float(a[m]) for a in group for m in ('reject1','reject2','timeout1','timeout2'))]
    return scores

def report():
    subprocess.run([sys.executable,'v10_report.py'],check=True)

if __name__=='__main__':
    with open('runs/v10_validate.lock','a') as guard,open('runs/v10.lock','a') as lock:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX)
        report()
        with open('runs/v10dev/effects.csv') as f:rs=score_routes(list(csv.DictReader(f)))
        with open('runs/v10dev/paired_qos.csv') as f:ms=score_schedules(list(csv.DictReader(f)))
        r=min(rs,key=rs.get)
        s=min(ms,key=ms.get)
        path=Path('runs/v10choice.json')
        spec=json.dumps(dict(route=r,scheduler=s,route_scores=rs,mode_scores=ms),indent=2)
        if path.exists() and path.read_text()!=spec:raise RuntimeError('Choice changed')
        path.write_text(spec)
        print(spec,flush=True)
        with open('runs/v9.lock','a') as prev,open('runs/v8.lock','a') as older:
            fcntl.flock(prev,fcntl.LOCK_EX)
            fcntl.flock(older,fcntl.LOCK_EX)
            arms=[('ahead','fifo')]+[(r,q) for q in ('fifo','quota','soft','sustain',s)]
            run('v10check',144000,32,[(50,50)],3,arms)
            report()
            run('v10load',144000,16,[(50,100),(50,25),(25,50)],3,arms)
            report()
