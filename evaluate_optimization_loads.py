"""Bounded offered-load diagnostic for frozen stage-1 development checkpoints."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import numpy as np
import torch

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
from run_routing_optimization import Teacher
from audit_concurrent_report import audit_case

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--scenarios', type=int, default=4)
    parser.add_argument('--seed-base', type=int, default=120000)
    parser.add_argument('--arms', nargs='+', choices=['existing','tuned_uniform','guided'])
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 50 or args.seed_base < 100000 or args.seed_base+args.scenarios>200000:
        parser.error('Use 1..50 development scenarios within validation seed range')
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    profile = dict(manifest['profile'], explicit_queue_events=True, enable_queue_dynamics=False,
                   max_link_attempts=1)
    agents, checkpoint_hashes = {}, {}
    for seed in manifest['args']['seeds']:
        for arm in (args.arms or manifest['arms']):
            path = args.directory/f'{arm}_seed_{seed}/checkpoints/best_model.pth'
            agent = TSGNNRouterAgent()
            agent.load(str(path))
            key = f'{arm}_seed_{seed}'
            agents[key] = agent
            checkpoint_hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    torch.set_num_threads(2)
    output = ROOT/'runs/optimization_loads_v1'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    sources = ['evaluate_optimization_loads.py', 'run_routing_optimization.py',
               'stage1_routing/concurrent_simulator.py', 'stage1_routing/enhanced_routing_env.py',
               'stage1_routing/ts_gnn_router.py', 'stage1_routing/experiment_protocol.py',
               'stage1_routing/budget_policies.py', 'audit_concurrent_report.py']
    for file in sources:
        target = output/'source_snapshot'/file
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/file,target)
    (output/'manifest.json').write_text(json.dumps(dict(profile=profile, training_directory=str(args.directory),
        checkpoint_sha256=checkpoint_hashes, scenarios=args.scenarios, scenario_seed_base=args.seed_base,
        selected_arms=args.arms or list(manifest['arms']),
        validation_only=True, packets_per_case=6, periods_ms=[50,200], deadlines_ms=[200,350],
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources},
        limitations=['short offered-load diagnostic, not long mobility or publication evidence',
                     'training proxy queues differ from actual event queues', 'strict expiry; no eventual PDR measured']), indent=2), encoding='utf-8')
    print('OUTPUT:',output,flush=True)
    methods = ['geographic','speed_max','local_teacher']+list(agents)
    cases = []
    for seed in range(args.seed_base,args.seed_base+args.scenarios):
        random.seed(seed)
        np.random.seed(seed)
        initial = EnhancedRoutingEnv(profile)
        initial.reset()
        if not initial._is_connected():
            raise RuntimeError('Initial generation exhausted')
        snapshot = initial.get_snapshot()
        for period in (50.,200.):
            for deadline in (200.,350.):
                for method in methods:
                    env = EnhancedRoutingEnv(profile)
                    env.load_snapshot(snapshot)
                    if method in agents:
                        policy = agents[method]
                    elif method=='local_teacher':
                        policy = Teacher()
                    else:
                        policy = LocalBaseline(env,method)
                    packets = [Packet(str(k),1,env.source,env.destination,12000,deadline,
                                      creation_time_ms=k*period) for k in range(6)]
                    result = ConcurrentPacketSimulator(env,lambda e:policy).run(packets)
                    audit_case(result)
                    cases.append(dict(seed=seed,period_ms=period,deadline_ms=deadline,method=method,**result))
        (output/'cases.json').write_text(json.dumps(cases),encoding='utf-8')
        print('completed seed',seed,flush=True)
    summary = []
    for period in (50.,200.):
        for deadline in (200.,350.):
            for method in methods:
                rows = [p for c in cases if (c['period_ms'],c['deadline_ms'],c['method'])==(period,deadline,method) for p in c['packets']]
                good = [r for r in rows if r['on_time']]
                summary.append(dict(period_ms=period,deadline_ms=deadline,method=method,count=len(rows),
                    on_time_rate=float(np.mean([r['on_time'] for r in rows])),
                    delivered_delay_ms=float(np.mean([r['total_delay_ms'] for r in good])) if good else None,
                    attempts_per_packet=float(np.mean([r['transmission_attempts'] for r in rows])),
                    waiting_ms=float(np.mean([r['waiting_ms'] for r in rows])),
                    reason_counts=dict(Counter(r['reason'] for r in rows))))
    (output/'report.json').write_text(json.dumps(dict(summary=summary,cases=cases,audit_passed=True),indent=2),encoding='utf-8')
    print('COMPLETE:',output,flush=True)


if __name__ == '__main__':
    main()
