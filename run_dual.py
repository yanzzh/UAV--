"""Development dual flow experiments. Output one audited result per case."""
import argparse, json, random
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from functools import lru_cache
import numpy as np
from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.dual_policy import DualPolicy
from audit_concurrent_report import audit_case
from stage1_routing.dual_observation import DualEnv

ROOT = Path(__file__).resolve().parent
RUN = next((ROOT/'runs/stage1_v4_scaleup').glob('*115132*'))
PROFILE = json.loads((RUN/'manifest.json').read_text())['profile']


class MaskEnv(EnhancedRoutingEnv):
    """One-hop policies consume only the same action mask and sampled neighbors."""
    def prepare_decision_observation(self):
        return {'candidate_mask': np.asarray(self.get_action_mask(), np.float32)}


@lru_cache(None)
def model(seed):
    import torch
    from verify_stage1_v4_frozen import load_agent
    torch.set_num_threads(1)
    return load_agent(RUN/f'rb_surv_tp_seed_{seed}/checkpoints/best_model.pth', PROFILE)


@lru_cache(None)
def learned_models(variant):
    import torch
    from stage1_routing.dual_ddqn import GraphQ
    torch.set_num_threads(1)
    folder='ddqn_rank' if variant=='rank' else 'ddqn_dual'
    nets=[]
    for seed in range(42,46):
        net=GraphQ()
        net.load_state_dict(torch.load(ROOT/f'runs/{folder}/{variant}{seed}.pt',map_location='cpu',weights_only=True))
        nets.append(net.eval())
    return nets


def simulate(args):
    out, nodes, seed, route, sched, period, duration, *extra = args
    critical, channel = extra or (50,None)
    path = Path(out)/f'{nodes}_{seed}_{route}_{sched}_{period}_{duration}.json'
    if path.exists():
        return
    random.seed(seed)
    np.random.seed(seed)
    config = dict(PROFILE, num_nodes=nodes, scheduler=sched, max_link_attempts=2)
    if channel is not None:
        config.update(channel_seed=channel)
    env_cls = MaskEnv if route in ('speed_max','load_aware_deadline','aware') else DualEnv
    env = env_cls(config)
    env.reset()
    assert env._is_connected()
    if channel is not None:
        np.random.seed(np.random.SeedSequence([channel,999999]).generate_state(1)[0])
    packets = sorted([Packet(f'{i}-{t}', i, env.source, env.destination, 12000, d,
                             priority=int(i==1), creation_time_ms=t)
                      for i,p,d,start in [(1,critical,150.,0),(2,period,350.,10)]
                      for t in range(start,duration,p)], key=lambda x:x.creation_time_ms)
    if route in ('rank','rankmix','lean','frugal','bound','tight','price','split','margin','economy'):
        from stage1_routing.dual_learning import Ranked
        policy=Ranked(env,learned_models('rank'),route)
    elif route in ('pure','blend','safe','cost','adaptive'):
        from stage1_routing.dual_learning import Learned
        policy=Learned(env,learned_models('cost' if route in ('cost','adaptive') else 'base'),route)
    elif route in ('aware','ahead'):
        policy = DualPolicy(env,route)
    elif route.startswith('mix'):
        policy = DualPolicy(env,'ahead',model(route[-2:]))
    elif route.startswith('tp'):
        policy = model(route[-2:])
    else:
        policy = LocalBaseline(env,route)
    engine = ConcurrentPacketSimulator(env,lambda e:policy)
    result = engine.run(packets)
    audit_case(result)
    records = []
    for i in (1,2):
        a = [r for r in result['packets'] if r['flow_id']==i]
        records.append(dict(nodes=nodes,seed=seed,route=route,sched=sched,period=period,
            critical_period=critical,channel=channel,duration=duration,flow=i,count=len(a),ok=sum(int(r['on_time']) for r in a),
            modes=engine.modes,decisions=getattr(policy,'calls',0),changes=getattr(policy,'changed',0),
            rejected=sum(r['reason']=='guard_drop' for r in a),
            timeout=sum(r['reason']=='timeout' for r in a),loss=sum(r['reason']=='link_loss' for r in a),
            wait=sum(r['waiting_ms'] for r in a), attempts=sum(r['transmission_attempts'] for r in a),
            service=sum(s['end_ms']-s['start_ms'] for r in a for s in r['trace'])))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(records))
    tmp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--start',type=int,default=130000)
    parser.add_argument('--count',type=int,default=12)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--duration',type=int,default=2000)
    parser.add_argument('--period',type=int,default=50)
    parser.add_argument('--nodes',nargs='+',type=int,default=[60,80])
    parser.add_argument('--routes',nargs='+',default=['speed_max','load_aware_deadline'])
    parser.add_argument('--sched',nargs='+',default=['fifo','edf','aging'])
    a=parser.parse_args()
    if not 100000<=a.start<a.start+a.count<=200000:
        parser.error('Use only development seeds [100000,200000)')
    if a.duration<=10 or a.period<=0 or min(a.nodes)<2:
        parser.error('Invalid traffic or node configuration')
    permitted={'frugal','bound','tight','price','split','margin','economy','rank','rankmix','lean','pure','blend','safe','cost','adaptive','speed_max','load_aware_deadline','twohop_budget','aware','ahead'}
    permitted.update(f'{prefix}{i}' for prefix in ('tp','mix') for i in range(42,46))
    if set(a.routes)-permitted or set(a.sched)-{'fifo','edf','aging','paced','guard','fair','reserve','soft','quota','pressure','switch'}:
        parser.error('Unsupported route or schedule')
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=list(product([a.out],range(a.start,a.start+a.count),a.nodes,a.sched,a.routes))
    with ProcessPoolExecutor(a.workers) as pool:
        for i,_ in enumerate(pool.map(simulate,[(o,n,s,r,q,a.period,a.duration) for o,s,n,q,r in jobs]),1):
            if i%12==0: print(i,len(jobs),flush=True)
