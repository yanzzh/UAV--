"""High-load study. Generate isolated sources, preserving locked experiments."""
from pathlib import Path
import json,hashlib,textwrap
src=Path('runs/v12src')
out=Path('runs/v13src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v12dev/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError(f)
s=(src/'learning12.py').read_text()
s=s.replace("        if self.method in ('once','twice') and", """        if self.method in ('thrift','reserveq'):
            # Restrict expensive overrides on stalled packets without dropping.
            waiting=self.e.accumulated_delay-self.e.spent_service_ms
            if self.e.used_changes>=1 or waiting>(20 if self.e.current_packet.priority else 12):
                return base
        if self.method in ('once','twice') and""")
s=s.replace("        if method in ('once','twice'):","        if method in ('once','twice','thrift','reserveq'):")
s=s.replace("        chosen=int(ids[score.argmax()])","""        if self.method in ('thrift','reserveq'):
            j=int(np.flatnonzero(ids==base)[0])
            service=12*x[ids,1]*(1+.1*x[ids,2])
            extra=service-service[j]-2000*(x[ids,0]-x[ids[j],0])/130
            # Compare pure service, not time saved by bypassing a busy receiver.
            limit=1.5 if self.e.current_packet.priority else .5
            if self.method=='reserveq':
                limit+=2.
                score[j]+=.12
            score[extra>limit]=-np.inf
        chosen=int(ids[score.argmax()])""")
(out/'learning13.py').write_text(s)
s=(src/'sim12.py').read_text()
s=s.replace("'meter','bypass','relief')","'meter','bypass','relief','fit','fitcap')")
s=s.replace('        self.bypasses=0','        self.bypasses=0\n        self.fitted=0')
s=s.replace("                    if self.scheduler in ('bypass','relief') and", """                    if self.scheduler in ('fit','fitcap') and discipline=='quota':
                        if self.scheduler=='fit' or delay_avg[node]<6 or max(ages,default=0)<12:
                            discipline='soft'
                    if self.scheduler in ('bypass','relief') and""")
s=s.replace("cap=40 if self.scheduler in ('meter','relief')","cap=40 if self.scheduler in ('meter','relief','fitcap')")
start=s.index("                s = states[queue[0]]\n                if node in busy:")
end=s.index("            if self.collect_diagnostics:",start)
body=s[start:end]
body=body.replace("                s = states[queue[0]]","""                s=states[candidate]
                if probe:
                    if (gap<=0 or s['status']!='queued' or s['ready_ms']>now or
                            s['retry_target'] is not None or s['hops']>=env.max_steps or
                            now>=s['packet'].creation_time_ms+s['packet'].deadline_ms):
                        continue
                    self.bypasses+=1
                    before=np.random.get_state()""")
body=body.replace("                    if not obs['candidate_mask'].any():","                    if not obs['candidate_mask'].any():\n                        if probe:np.random.set_state(before)")
body=body.replace("                if target in busy:","""                if probe:
                    # Never delay the head past its receiver's current release.
                    length=float(quality.delay+env._transmission_delay_ms(quality,p.size_bits))
                    if target in busy or length>gap or now+length>p.creation_time_ms+p.deadline_ms:
                        np.random.set_state(before)
                        continue
                    self.fitted+=1
                    queue.remove(candidate)
                    queue.appendleft(candidate)
                if target in busy:
                    if not probe and self.scheduler in ('fit','fitcap'):
                        gap=busy_until[target]-now""")
body=body.replace("                if s['hops'] >= env.max_steps:", "                if s['hops'] >= env.max_steps:")
s=s[:start]+"""                candidates=[queue[0]]
                if self.scheduler in ('fit','fitcap') and node not in busy and len(queue)>1:
                    candidates=list(queue)[:3]
                gap=0.
                for probe,candidate in enumerate(candidates):
"""+textwrap.indent(body,'    ')+"""                    break
"""+s[end:]
(out/'sim13.py').write_text(s)
s=(src/'run12.py').read_text().replace('learning12','learning13').replace('sim12','sim13').replace("'once','twice'","'once','twice','thrift','reserveq'").replace('bypass_probes=engine.bypasses,','bypass_probes=engine.bypasses,filled_gaps=engine.fitted,')
(out/'run13.py').write_text(s)
