"""Reproducible changes on top of the checked V7 implementation."""
import hashlib,json
from pathlib import Path
from subprocess import run
import sys
if not Path('runs/v7src/run7.py').exists():
    run([sys.executable,'build_v7.py'],check=True)
for f,h in json.loads(Path('runs/v7check/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
        raise RuntimeError(f)
src=Path('runs/v7src')
out=Path('runs/v8src')
out.mkdir(exist_ok=True)
s=(src/'learning7.py').read_text()
s=s.replace("        if method in ('fusion','selective'):", """        if method in ('budget','horizon'):
            # Project cumulative link service, excluding queueing.
            expected=12*x[ids,1]*(1+.1*x[ids,2])
            step=expected-2000*x[ids,0]/130
            projected=self.e.spent_service_ms+12000*x[ids[0],9]/130
            pressure=np.clip((projected-84.)/22.,0.,1.)
            if method=='horizon':
                succ=z[ids]
                extra=12*succ[:,:,1]*(1+.1*succ[:,:,2])-2000*succ[:,:,0]/130
                valid=m[ids] & (succ[:,:,0]>0)
                best=np.min(np.where(valid,extra,np.inf),axis=1)
                # No extra service after reaching the destination.
                terminal=x[ids,5]>.5
                step+=np.where(terminal,0.,np.where(np.isfinite(best),best,5.))
            price=(.008+.038*pressure)*(.65 if self.e.current_packet.priority else 1.)
            score-=price*np.clip(step,-5.,16.)
            method='margin'
        if method in ('fusion','selective'):""")
(out/'learning8.py').write_text(s)
s=(src/'sim7.py').read_text()
s=s.replace("'sustain')","'sustain','rescue')").replace('                env.step_count =',"""                env.spent_service_ms=sum(row['end_ms']-row['start_ms'] for row in s['trace'])
                env.step_count =""")
s=s.replace('                    discipline=choose_mode(ages,delay_avg[node])','''                    discipline=choose_mode(ages,delay_avg[node])
                    if self.scheduler=='rescue' and discipline!='fifo':
                        discipline='soft' ''')
s=s.replace('                            return state[\'queue_enter\'] + penalty - urgency',"""                            if self.scheduler=='rescue':
                                age=now-state['queue_enter']
                                # No rejections. Bound ordinary-flow delay while
                                # favoring feasible critical packets in a backlog.
                                if not pkt.priority and age>=18:
                                    return state['queue_enter']-18.
                                penalty=12. if slack < -8. else 0.
                                urgency=(13. if delay_avg[node]>=5 else 7.) if pkt.priority and -8.<=slack<55. else 0.
                            return state['queue_enter'] + penalty - urgency""")
(out/'sim8.py').write_text(s)
s=(src/'run7.py').read_text().replace('learning7','learning8').replace('sim7','sim8').replace("'fusion','selective'","'fusion','selective','budget','horizon'")
(out/'run8.py').write_text(s)
