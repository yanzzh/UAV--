"""Compare paid bounded link retries under shared resources; development only."""
import argparse
from collections import Counter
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
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from audit_concurrent_report import audit_case

ROOT = Path(__file__).resolve().parent
METHODS = ('geographic', 'speed_max', 'twohop_budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=3)
    parser.add_argument('--seed-base', type=int, default=112000)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 100:
        parser.error('scenarios must be in [1,100]')
    if args.seed_base < 100000 or args.seed_base + args.scenarios > 200000:
        parser.error('Development seeds must remain in validation range')
    profile = json.loads((ROOT / 'configs/research_v4.json').read_text(encoding='utf-8'))
    profile.update(require_connected_topology=True, enable_queue_dynamics=False, explicit_queue_events=True,
                   retry_backoff_ms=1.)
    output = ROOT / 'runs' / 'arq_controls_v1' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['run_arq_controls.py', 'stage1_routing/concurrent_simulator.py', 'stage1_routing/enhanced_routing_env.py',
             'stage1_routing/experiment_protocol.py', 'stage1_routing/budget_policies.py', 'common/packet.py',
             'common/__init__.py', 'stage1_routing/__init__.py', 'audit_concurrent_report.py', 'configs/research_v4.json']
    hashes = {}
    for file in files:
        target = output / 'source_snapshot' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / file, target)
        hashes[file] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output / 'manifest.json').write_text(json.dumps(dict(profile=profile, scenario_seed_base=args.seed_base,
        scenarios=args.scenarios, packets_per_case=6, deadlines_ms=[350.], periods_ms=[50., 200.],
        max_link_attempts=[1, 3], fault_window_ms=[100., 400.], methods=METHODS,
        validation_only=True, control_plane_cost_not_modeled=True, source_sha256=hashes), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    cases = []
    for seed in range(args.seed_base, args.seed_base + args.scenarios):
        random.seed(seed)
        np.random.seed(seed)
        initial = EnhancedRoutingEnv(profile)
        initial.reset()
        snapshot = initial.get_snapshot()
        graph = nx.from_numpy_array(initial._connectivity_mask)
        path = nx.shortest_path(graph, initial.source, initial.destination) if nx.has_path(graph, initial.source, initial.destination) else []
        outage = {path[len(path)//2]} if len(path) > 2 else {initial.source}
        for period in (50., 200.):
            for fault in (False, True):
                for attempts in (1, 3):
                    for method in METHODS:
                        env = EnhancedRoutingEnv(dict(profile, max_link_attempts=attempts))
                        env.load_snapshot(snapshot)
                        packets = [Packet(str(k), 1, env.source, env.destination, 12000, 350., creation_time_ms=k*period) for k in range(6)]
                        windows = [(100., 400., outage)] if fault else []
                        result = ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e, method), windows).run(packets)
                        audit_case(result)
                        cases.append(dict(seed=seed, period_ms=period, fault=fault,
                                          method=method, outage_nodes=sorted(outage) if fault else [], **result))
        print('completed seed', seed, flush=True)
    summaries = []
    for period in (50., 200.):
        for fault in (False, True):
            for attempts in (1, 3):
                for method in METHODS:
                    rows = [p for c in cases if c['period_ms'] == period and c['fault'] == fault and c['max_link_attempts'] == attempts and c['method'] == method for p in c['packets']]
                    row = dict(period_ms=period, fault=fault, max_link_attempts=attempts, method=method,
                               packet_count=len(rows), on_time_rate=float(np.mean([p['on_time'] for p in rows])),
                               attempts_per_packet=float(np.mean([p['transmission_attempts'] for p in rows])),
                               retries_per_packet=float(np.mean([p['retry_attempts'] for p in rows])),
                               waiting_ms=float(np.mean([p['waiting_ms'] for p in rows])),
                               reason_counts=dict(Counter(p['reason'] for p in rows)))
                    summaries.append(row)
                    print(row, flush=True)
    (output / 'report.json').write_text(json.dumps(dict(summary=summaries, cases=cases,
        audit_passed=True, note='Abstract fixed-backoff bounded ARQ, not full IEEE MAC; no packet replication'), indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
