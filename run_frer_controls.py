"""Development-only fixed-route replication controls on one event timeline."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import networkx as nx
import numpy as np

from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage2_frer.concurrent_frer import ConcurrentFRERSimulator, SourceBranchPolicy
from audit_frer_report import audit_frer

ROOT = Path(__file__).resolve().parent
ARMS = {'single': (1, 1, False), 'arq3': (1, 3, False),
        'copy2_same': (2, 1, False), 'copy2_diverse': (2, 1, True)}
METHODS = ('geographic', 'speed_max', 'twohop_budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=8)
    parser.add_argument('--seed-base', type=int, default=114000)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 100 or args.seed_base < 100000 or args.seed_base+args.scenarios > 200000:
        parser.error('Use 1..100 scenarios within development seed range [100000,200000)')
    profile = json.loads((ROOT/'configs/research_v4.json').read_text(encoding='utf-8'))
    profile.update(require_connected_topology=True, enable_queue_dynamics=False,
                   explicit_queue_events=True, retry_backoff_ms=1.)
    output = ROOT/'runs/frer_controls_v1'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['run_frer_controls.py', 'audit_frer_report.py', 'audit_concurrent_report.py',
             'stage2_frer/concurrent_frer.py', 'stage2_frer/__init__.py',
             'stage1_routing/concurrent_simulator.py', 'stage1_routing/enhanced_routing_env.py',
             'stage1_routing/experiment_protocol.py', 'stage1_routing/budget_policies.py',
             'stage1_routing/routing_metrics.py', 'stage1_routing/__init__.py',
             'common/packet.py', 'common/__init__.py', 'configs/research_v4.json']
    hashes = {}
    for file in files:
        target = output/'source_snapshot'/file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/file, target)
        hashes[file] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(dict(profile=profile, scenarios=args.scenarios,
        seed_base=args.seed_base, methods=METHODS, arms=ARMS, validation_only=True,
        routing_frozen=True, control_plane_cost_not_modeled=True, source_sha256=hashes), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    cases = []
    for seed in range(args.seed_base, args.seed_base+args.scenarios):
        random.seed(seed)
        np.random.seed(seed)
        env = EnhancedRoutingEnv(profile)
        env.reset()
        snapshot = env.get_snapshot()
        path = nx.shortest_path(nx.from_numpy_array(env._connectivity_mask), env.source, env.destination)
        failed = {path[len(path)//2]} if len(path)>2 else {env.source}
        for period in (50., 200.):
            for fault in (False, True):
                for method in METHODS:
                    for arm, (copies, attempts, diverse) in ARMS.items():
                        env = EnhancedRoutingEnv(dict(profile, max_link_attempts=attempts))
                        env.load_snapshot(snapshot)
                        def factory(e, index):
                            base = LocalBaseline(e, method)
                            return SourceBranchPolicy(e, base, index) if diverse else base
                        packets = [Packet(str(k), 1, env.source, env.destination, 12000, 350.,
                                          creation_time_ms=k*period) for k in range(6)]
                        windows = [(100., 400., failed)] if fault else []
                        result = ConcurrentFRERSimulator(env, factory, copies, windows).run(packets)
                        audit_frer(result)
                        cases.append(dict(seed=seed, period_ms=period, fault=fault, method=method, arm=arm, **result))
        # Retain completed scenario traces if an interruption occurs.
        (output/'cases.json').write_text(json.dumps(cases), encoding='utf-8')
        print('completed seed', seed, flush=True)
    summary = []
    for period in (50., 200.):
        for fault in (False, True):
            for method in METHODS:
                for arm in ARMS:
                    rows = [p for c in cases if (c['period_ms'], c['fault'], c['method'], c['arm']) ==
                            (period, fault, method, arm) for p in c['original_packets']]
                    summary.append(dict(period_ms=period, fault=fault, method=method, arm=arm,
                        original_count=len(rows), on_time_rate=float(np.mean([r['on_time'] for r in rows])),
                        attempts_per_original=float(np.mean([r['transmission_attempts'] for r in rows])),
                        service_ms_per_original=float(np.mean([r['service_time_ms'] for r in rows])),
                        duplicates=sum(r['duplicate_packets'] for r in rows)))
    (output/'report.json').write_text(json.dumps(dict(summary=summary, cases=cases, audit_passed=True,
        note='Development controls only; fixed routing, no joint optimization, no early cancellation'), indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
