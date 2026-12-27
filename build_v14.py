"""Isolate V14 and paired component ablations without changing old runners."""
from pathlib import Path
import json,hashlib
src=Path('runs/v13src')
out=Path('runs/v14src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v13dev/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError(f)
s=(src/'learning13.py').read_text()
s=s.replace('        self.overrode=False','''        self.overrode=False
        if self.method in ('focus','focusprice') and (not self.e.current_packet.priority or self.e.used_changes>=1):
            return base''')
s=s.replace('        q,reg,success=preds.mean(0).T', '''        if self.method=='noaux':
            preds[:,:,1:]=0.
        q,reg,success=preds.mean(0).T''')
s=s.replace("if self.method != 'rank':","if self.method not in ('rank','nospeed'):")
s=s.replace('        method=self.method','''        method=self.method
        if method in ('nomsg','norank','noaux','nospeed','priced'):
            method='budget'
        if method in ('focus','focusprice'):
            method='budget'
        if method=='nores':
            method='margin' ''')
s=s.replace('            score-=.04*np.maximum(airtime-airtime[j],0.)',"""            if self.method!='nores':
                score-=.04*np.maximum(airtime-airtime[j],0.)""")
s=s.replace("        if self.method in ('once','twice'):", "        if self.method in ('once','twice','focus','focusprice'):")
(out/'learning14.py').write_text(s)
s=(src/'run13.py').read_text().replace('learning13','learning14').replace('sim13','sim14')
s=s.replace("'thrift','reserveq'","'thrift','reserveq','nomsg','norank','noaux','nores','nospeed','focus','focusprice','priced'")
s=s.replace("policy=Ranked(env,learned_models('rank'),route)","""weights='priced' if route=='focusprice' else route if route in ('nomsg','norank','noaux','priced') else 'rank'
        policy=Ranked(env,learned_models(weights),route)""")
s=s.replace("    nets=[]","""    if variant in ('nomsg','norank','noaux','priced'):
        folder='ablate14'
    if variant=='nomsg':
        from train_ablate14 import FlatQ as GraphQ
    nets=[]""")
(out/'run14.py').write_text(s)
s=(src/'sim13.py').read_text()
s=s.replace("'relief','fit','fitcap')","'relief','fit','fitcap','window','caponly','switchsoft','strict')")
s=s.replace("if discipline in ('switch','sustain'", "if discipline in ('switch','sustain'").replace("'switchsoft','strict'):", "'switchsoft','strict'):")
s=s.replace('                    discipline=choose_mode(ages,delay_avg[node])',"""                    discipline=choose_mode(ages,delay_avg[node])
                    if self.scheduler=='strict':
                        discipline='strict'
                    if self.scheduler=='switchsoft' and discipline=='quota':
                        discipline='soft'""")
s=s.replace("('fit','fitcap')", "('fit','fitcap','window')").replace("('fit','fitcap','window') and discipline=='quota'", "('fit','fitcap','window','caponly') and discipline=='quota'")
s=s.replace("('meter','relief','fitcap')","('meter','relief','fitcap','window','caponly')")
s=s.replace("if discipline in ('edf', 'aging',","if discipline in ('strict','edf', 'aging',").replace("                        if discipline == 'edf':","""                        if discipline=='strict':
                            return (-int(pkt.priority),state['queue_enter'])
                        if discipline == 'edf':""")
s=s.replace('                        if target in busy or length>gap or',"""                        allowance=0.
                        if self.scheduler=='window':
                            head=states[queue[0]]
                            hp=head['packet']
                            slack=hp.creation_time_ms+hp.deadline_ms-now-env._get_distance(node,hp.destination)/130.
                            if (p.priority and not hp.priority and slack>20 and
                                    now-head['queue_enter']<15 and head.get('lent_at')!=head['queue_enter']):
                                allowance=min(3.,.1*slack)
                        if target in busy or length>gap+allowance or""")
s=s.replace('                        self.fitted+=1',"""                        if length>gap:
                            head['lent_at']=head['queue_enter']
                            self.borrowed+=1
                        self.fitted+=1""").replace('        self.fitted=0','        self.fitted=0\n        self.borrowed=0')
(out/'sim14.py').write_text(s)
p=out/'run14.py'
p.write_text(p.read_text().replace('filled_gaps=engine.fitted,','filled_gaps=engine.fitted,borrowed=engine.borrowed,'))
