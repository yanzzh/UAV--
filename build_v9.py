"""Generate V9 alongside frozen V8. Only stage two changes contention ordering."""
from pathlib import Path
import hashlib,json
src=Path('runs/v8src')
out=Path('runs/v9src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v8dev/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
        raise RuntimeError(f)
s=(src/'learning8.py').read_text()
s=s.replace("        if method=='price':", """        if method in ('trade','guarded'):
            # Price the excess airtime of a detour over the baseline action.
            # Discount the price when the predicted next receiver is busy.
            j=int(np.flatnonzero(ids==base)[0])
            air=12*x[ids,1]*(1+.1*x[ids,2])
            delta=air-air[j]-2000*(x[ids,0]-x[ids[j],0])/130.
            busy=12*x[ids[j],4]+8*x[ids[j],3]
            price=.017 if self.e.current_packet.priority else .030
            score-=price*np.clip(delta-0.5*busy,0.,14.)
            if method=='guarded':
                # Preserve alternatives around local minima and blocked relays.
                speed=x[ids,7]
                if busy<1 and speed.max()>.45:
                    score[speed<.57*speed.max()]=-np.inf
            method='margin'
        if method=='price':""")
(out/'learning9.py').write_text(s)
s=(src/'sim8.py').read_text()
s=s.replace("'sustain','rescue')","'sustain','rescue','drain','balance')")
s=s.replace('            for node, queue in enumerate(queues):\n                discipline = self.scheduler','''            arbitration=enumerate(queues)
            if self.scheduler in ('drain','balance'):
                # Resolve simultaneous half-duplex requests by local backlog and
                # oldest waiting time. Preserve node order for uncongested ties.
                def contention(item):
                    node,queue=item
                    waiting=[states[i] for i in queue if states[i]['status']=='queued']
                    if not waiting:
                        return 0.
                    age=now-min(s['queue_enter'] for s in waiting)
                    if len(waiting)==1 and age<6.:
                        return 0.
                    return -(age+6*min(len(waiting)-1,3))
                arbitration=sorted(((i,q) for i,q in arbitration if q),key=contention)
            for node,queue in arbitration:
                discipline = self.scheduler''')
s=s.replace("                    if self.scheduler=='rescue' and discipline!='fifo':","""                    if self.scheduler=='drain':
                        discipline='fifo'
                    if self.scheduler=='balance' and discipline!='fifo':
                        discipline='soft'
                    if self.scheduler=='rescue' and discipline!='fifo':""")
s=s.replace("                            if self.scheduler=='rescue':","""                            if self.scheduler=='balance':
                                # Restore age order for old ordinary packets.
                                age=now-state['queue_enter']
                                if not pkt.priority and age>=12.:
                                    return state['queue_enter']-10.
                                urgency=7. if pkt.priority and -3.<=slack<45. else 0.
                                penalty=8. if slack< -8. else 0.
                            if self.scheduler=='rescue':""")
(out/'sim9.py').write_text(s)
s=(src/'run8.py').read_text().replace('learning8','learning9').replace('sim8','sim9').replace("'budget','horizon'","'budget','horizon','trade','guarded'")
(out/'run9.py').write_text(s)
