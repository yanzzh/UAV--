"""Predeclared development selection, no selection on the new test block."""
import csv,json,fcntl,subprocess,sys
from pathlib import Path
from v9 import run

def score_routes(rows):
    scores={}
    for r in ('price','margin','budget','horizon','trade','guarded'):
        rows_r=[a for a in rows if a['route']==r and a['sched']=='fifo']
        assert sorted(int(d['nodes']) for d in rows_r)==[60,80]
        assert all(int(d['n'])==20 and int(d['reps'])==2 for d in rows_r)
        gaps=[]; risks=[]
        for a in rows_r:
            k,l,b,c=map(float,[a['critical_pp'],a['lo'],a['normal_pp'],a['cost_pct']])
            gaps.append(max(0,3-k)+max(0,.001-l)+max(0,-2-b)+max(0,c-5))
            risks.append(max(0,c-3)+max(0,-b))
        scores[r]=[max(gaps),sum(gaps),max(risks),-min(float(d['critical_pp']) for d in rows_r)]
    return scores

def score_modes(rows):
    scores={}
    for s in ('drain','balance','rescue'):
        pairs=[a for a in rows if a['sched']==s and a['reference']=='margin_fifo']
        assert len(pairs)==2
        risks=[]
        for a in pairs:
            k,b,c,t1,t2=map(float,[a['critical'],a['normal'],a['cost'],a['timeout1'],a['timeout2']])
            risks.append(max(0,t1)+max(0,t2)+max(0,-k)+max(0,-b)+max(0,c-1))
        scores[s]=[max(risks),sum(risks),sum(float(a['timeout1'])+float(a['timeout2']) for a in pairs)]
    return scores

def report():
    subprocess.run([sys.executable,'v9_report.py'],check=True)

if __name__=='__main__':
    with open('runs/v9_validate.lock','a') as guard,open('runs/v9.lock','a') as lock:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX)
        report()
        with open('runs/v9dev/effects.csv') as f:rs=score_routes(list(csv.DictReader(f)))
        with open('runs/v9dev/paired_qos.csv') as f:ms=score_modes(list(csv.DictReader(f)))
        r=min(rs,key=rs.get)
        s=min(ms,key=ms.get)
        path=Path('runs/v9choice.json')
        spec=json.dumps(dict(route=r,scheduler=s,route_scores=rs,mode_scores=ms),indent=2)
        if path.exists() and path.read_text()!=spec:raise RuntimeError('Choice changed')
        path.write_text(spec)
        print(spec,flush=True)
        # Avoid oversubscribing the same workstation.
        with open('runs/v8.lock','a') as v8:
            fcntl.flock(v8,fcntl.LOCK_EX)
            arms=[('ahead','fifo')]+[(r,q) for q in ('fifo','quota','soft','sustain',s)]
            run('v9check',143000,32,[(50,50)],3,arms)
            report()
            run('v9load',143000,16,[(50,100),(50,25),(25,50)],3,arms)
            report()
