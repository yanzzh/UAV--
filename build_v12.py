"""Versioned V12: count actual departures, never charge deferred decisions."""
from pathlib import Path
import hashlib,json
src=Path('runs/v10src')
out=Path('runs/v12src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v10dev/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError(f)
s=(src/'learning10.py').read_text().replace('        ids=np.flatnonzero(obs', '''        self.overrode=False
        if self.method in ('once','twice') and self.e.used_changes >= (1 if self.method=='once' else 2):
            return base
        ids=np.flatnonzero(obs''')
s=s.replace("        if method=='split':","""        if method in ('once','twice'):
            method='budget'
        if method=='split':""")
s=s.replace('        chosen=int(ids[score.argmax()])','''        if self.method in ('once','twice'):
            # Spend the limited corrections only on clear preferences.
            score[ids==base]+=.06
        chosen=int(ids[score.argmax()])
        self.overrode=chosen!=base''')
(out/'learning12.py').write_text(s)
s=(src/'sim10.py').read_text()
s=s.replace("'rescue','stagger','meter')","'rescue','stagger','meter','bypass','relief')")
s=s.replace("        self.holds = 0","        self.holds = 0\n        self.bypasses=0\n        self.changes=0")
s=s.replace('                    if self.scheduler in (\'stagger\',\'meter\'):',"""                    if self.scheduler in ('bypass','relief') and discipline=='quota':
                        if self.scheduler=='bypass' or delay_avg[node]<5 or max(ages,default=0)<10:
                            discipline='soft'
                    if self.scheduler in ('stagger','meter'):""")
s=s.replace("cap=40 if self.scheduler=='meter'", "cap=40 if self.scheduler in ('meter','relief')")
needle="                s = states[queue[0]]\n                if node in busy:"
assert s.count(needle)==1
s=s.replace(needle,"""                if self.scheduler in ('bypass','relief') and node not in busy and len(queue)>1:
                    # Skip a previously blocked receiver for the rest of its
                    # current service only. Limit to one bypass per queue visit.
                    head=states[queue[0]]
                    blocked=head.get('blocked_rx')
                    if (blocked in busy and busy_until[blocked]-now>=3.
                            and head.get('passed_at')!=head['queue_enter']):
                        for pid in list(queue)[1:]:
                            other=states[pid]
                            if (other['status']=='queued' and other['ready_ms']<=now
                                and other['hops']<env.max_steps and other.get('blocked_rx') not in busy):
                                head['passed_at']=head['queue_enter']
                                queue.remove(pid)
                                queue.appendleft(pid)
                                self.bypasses+=1
                                break
                s = states[queue[0]]
                if node in busy:""")
s=s.replace('                env.spent_service_ms=',"                env.used_changes=s.get('changes',0)\n                env.spent_service_ms=")
s=s.replace("                    s['wait_cause'] = 'selected_receiver_busy'","                    s['blocked_rx']=target\n                    s['wait_cause'] = 'selected_receiver_busy'")
s=s.replace("                s['status'] = 'inflight'", """                s.pop('blocked_rx',None)
                if s['retry_target'] is None and getattr(policy,'overrode',False):
                    s['changes']=s.get('changes',0)+1
                    self.changes+=1
                    if policy.method in ('once','twice'):
                        assert s['changes']<=(1 if policy.method=='once' else 2)
                s['status'] = 'inflight'""")
(out/'sim12.py').write_text(s)
s=(src/'run10.py').read_text().replace('learning10','learning12').replace('sim10','sim12').replace("'hybrid','terminal'","'hybrid','terminal','once','twice'").replace('holds=engine.holds,','holds=engine.holds,committed_changes=engine.changes,bypass_probes=engine.bypasses,')
(out/'run12.py').write_text(s)
