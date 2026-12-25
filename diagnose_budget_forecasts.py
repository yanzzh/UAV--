"""Check first-decision hand-built risk/time proxies, without fitting on validation."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import uuid

import numpy as np

from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.packet_route_simulator import PacketRouteSimulator

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.scenarios <= 1000:
        parser.error('scenarios must be in [1,1000]')
    profile = json.loads((ROOT / 'configs/research_v3.json').read_text(encoding='utf-8'))
    profile['require_connected_topology'] = True
    output = ROOT / 'runs' / 'forecast_diagnostics' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['diagnose_budget_forecasts.py', 'stage1_routing/budget_policies.py',
             'stage1_routing/experiment_protocol.py', 'stage1_routing/packet_route_simulator.py',
             'stage1_routing/enhanced_routing_env.py', 'configs/research_v3.json']
    (output / 'manifest.json').write_text(json.dumps(dict(profile=profile, count=args.scenarios,
        validation_only=True, seed_base=106000, deadlines=[200., 350.],
        sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    rows = []
    for seed in range(106000, 106000 + args.scenarios):
        random.seed(seed)
        np.random.seed(seed)
        env = EnhancedRoutingEnv(profile)
        env.reset()
        snapshot = env.get_snapshot()
        for deadline in (200., 350.):
            for method in ('speed_max', 'deadline_speed', 'twohop_budget'):
                env.load_snapshot(snapshot)
                packet = Packet(str(seed), seed, env.source, env.destination, 12000, deadline)
                result = PacketRouteSimulator(env, LocalBaseline(env, method)).route_packet(packet).to_dict()
                first = next((r['decision'] for r in result['hop_trace'] if r['decision']), None)
                rows.append(dict(seed=seed, deadline_ms=deadline, method=method, first_forecast=first, **result))
    summary = []
    for deadline in (200., 350.):
        for method in ('speed_max', 'deadline_speed', 'twohop_budget'):
            cases = [r for r in rows if r['method'] == method and r['deadline_ms'] == deadline and r['first_forecast']]
            y = np.array([float(r['on_time']) for r in cases])
            p = np.array([r['first_forecast']['on_time_proxy'] for r in cases])
            cell = dict(deadline_ms=deadline, method=method, forecast_count=len(cases),
                        actual_on_time_rate=float(y.mean()) if len(y) else None,
                        mean_on_time_proxy=float(p.mean()) if len(p) else None,
                        descriptive_brier=float(np.mean((p - y) ** 2)) if len(p) else None,
                        high_proxy_failed_count=int(((p >= .5) & (y == 0)).sum()),
                        zero_proxy_succeeded_count=int(((p == 0) & (y == 1)).sum()),
                        first_modes=dict(Counter(r['first_forecast']['mode'] for r in cases)))
            summary.append(cell)
            print(cell, flush=True)
    (output / 'report.json').write_text(json.dumps(dict(summary=summary, episodes=rows,
        note='Uncalibrated proxies, descriptive validation diagnostics; no fitting, no test-set claim'), indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
