"""Build the new candidates against the frozen V8 control implementation."""
from pathlib import Path
import hashlib,json
src=Path('runs/v8src')
out=Path('runs/v10src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v8check/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError(f)
s=(src/'learning8.py').read_text()
s=s.replace("        if method=='price':", """        if method in ('hybrid','terminal'):
            # Spend learned detours early. When prior hops have already
            # exhausted the service reserve, use the stricter speed filter.
            estimate=self.e.spent_service_ms+12000*x[ids[0],9]/130
            method='price' if estimate>=(96 if self.e.current_packet.priority else 91) else 'budget'
        if method=='price':""")
s=s.replace('        chosen=int(ids[score.argmax()])', '''        if self.method=='terminal':
            # For a visible destination, compare direct and relay completion
            # with actual first-hop estimates, then price avoidable excess time.
            succ=z[ids]
            direct=x[ids,5]>.5
            t1=12*x[ids,1]*(1+.1*x[ids,2])
            wait=12*x[ids,4]+8*x[ids,3]
            t2=12*succ[:,:,1]*(1+.1*succ[:,:,2])
            final=m[ids] & (succ[:,:,5]>.5)
            tail=np.min(np.where(final,t2+8*succ[:,:,3]+np.maximum(0,12*succ[:,:,4]-t1[:,None]),np.inf),axis=1)
            eta=t1+wait+np.where(direct,0,tail)
            if eta.min()<20:
                score-=.09*np.minimum(eta-eta.min(),9.)
        chosen=int(ids[score.argmax()])''')
(out/'learning10.py').write_text(s)
s=(src/'sim8.py').read_text()
s=s.replace("'sustain','rescue')","'sustain','rescue','stagger','meter')")
s=s.replace('        self.modes = {}','''        self.modes = {}
        self.holds = 0
        last_critical_relay = None''')
s=s.replace('            nonlocal wake_at','            nonlocal wake_at, last_critical_relay')
s=s.replace("                    if self.scheduler=='rescue' and discipline!='fifo':","""                    if self.scheduler in ('stagger','meter'):
                        # Allow rare rejection only during prolonged contention.
                        if self.scheduler=='stagger' or delay_avg[node]<8 or max(ages,default=0)<15:
                            discipline='soft' if discipline!='fifo' else 'fifo'
                    if self.scheduler=='rescue' and discipline!='fifo':""")
s=s.replace("cap=20 if self.scheduler=='sustain' else 10","cap=40 if self.scheduler=='meter' else (20 if self.scheduler=='sustain' else 10)")
s=s.replace("                busy[node] = busy[target] = p.packet_id", """                if node==p.source and p.priority and self.scheduler in ('stagger','meter'):
                    last_critical_relay=target
                busy[node] = busy[target] = p.packet_id""")
s=s.replace("                if kind == 'arrival':", """                if kind == 'arrival' and self.scheduler in ('stagger','meter'):
                    p=s['packet']
                    relay=last_critical_relay
                    # One bounded source deferral. The original creation and
                    # expiry events remain unchanged, so all holding counts.
                    if not p.priority and relay is not None and relay in busy and not queues[p.source]:
                        hold=min(12.,busy_until[relay]-now+2.,p.deadline_ms/10.)
                        if hold>0:
                            self.holds+=1
                            push(now+hold,1,'release',pid)
                            pump(now)
                            continue
                if kind in ('arrival','release'):""")
(out/'sim10.py').write_text(s)
s=(src/'run8.py').read_text().replace('learning8','learning10').replace('sim8','sim10').replace("'budget','horizon'","'budget','horizon','hybrid','terminal'").replace("modes=engine.modes,","modes=engine.modes,holds=engine.holds,")
(out/'run10.py').write_text(s)
