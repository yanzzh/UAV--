"""Add explicit controls to frozen outcomes; never refit or rewrite original reports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from common.packet import Packet
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.risk_predictor import FEATURE_NAMES, RiskPredictor, SourceExpertSelector
from run_risk_calibration import assess, make_env, verify_live


class ProxyPredictor:
    def predict(self, features):
        return np.asarray(features)[:, FEATURE_NAMES.index('on_time_proxy')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assessment', type=Path)
    parser.add_argument('frozen_model', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = json.loads((args.assessment / 'validation.json').read_text(encoding='utf-8'))
    model_report = json.loads((args.frozen_model / 'report.json').read_text(encoding='utf-8'))
    calibration = json.loads((args.frozen_model / 'calibration.json').read_text(encoding='utf-8'))
    prior = float(np.mean([r['on_time'] for r in calibration if r['features'] is not None]))
    predictor = RiskPredictor(args.frozen_model / 'predictor.pt')
    result = assess(rows, predictor, *model_report['proxy_calibration'], prior)
    profile = json.loads((args.assessment / 'manifest.json').read_text(encoding='utf-8'))['profile']
    live = verify_live(profile, predictor, result)
    for selected in result['selections'][:12]:
        env = make_env(profile, selected['seed'])
        packet = Packet('proxy-replay', selected['seed'], env.source, env.destination, 12000, selected['deadline_ms'])
        actual = PacketRouteSimulator(env, SourceExpertSelector(env, ProxyPredictor())).route_packet(packet)
        if actual.path != selected['proxy_path'] or actual.on_time != selected['proxy_on_time'] or not np.isclose(actual.total_delay_ms, selected['proxy_delay_ms']):
            raise AssertionError('Proxy controller replay disagrees')
    provenance = dict(frozen_model_sha256=hashlib.sha256((args.frozen_model / 'predictor.pt').read_bytes()).hexdigest(),
                      data_sha256=hashlib.sha256((args.assessment / 'validation.json').read_bytes()).hexdigest(),
                      no_fitting=True, constant_prior_calibration_only=prior,
                      conditional_live_replays=len(live), proxy_live_replays=min(12, len(result['selections'])))
    provenance['analysis_source_sha256'] = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in ('reassess_risk_controls.py', 'run_risk_calibration.py', 'stage1_routing/risk_predictor.py')}
    lookup = {(r['seed'], r['deadline_ms'], r['expert']): float(r['on_time']) for r in rows}
    paired = {}
    rng = np.random.RandomState(71)
    for reference in ('speed_max', 'twohop_budget', 'geographic', 'proxy_selector'):
        by_seed = {}
        for selected in result['selections']:
            seed, deadline = selected['seed'], selected['deadline_ms']
            value = float(selected['proxy_on_time']) if reference == 'proxy_selector' else lookup[seed, deadline, reference]
            by_seed.setdefault(seed, []).append(float(selected['on_time']) - value)
        delta = np.array([np.mean(v) for v in by_seed.values()])
        bootstrap = delta[rng.randint(0, len(delta), size=(10000, len(delta)))].mean(1)
        paired[reference] = dict(scenarios=len(delta), macro_difference=float(delta.mean()),
                                exploratory_interval=[float(v) for v in np.percentile(bootstrap, [2.5, 97.5])])
    output = args.assessment / 'controlled_assessment.json'
    output.write_text(json.dumps(dict(provenance=provenance, assessment=result, scenario_paired=paired), indent=2), encoding='utf-8')
    print('PROBABILITIES:', result['probability_metrics'])
    print('POLICIES:', result['policy_on_time'])
    print('PAIRED:', paired)
    print('OUTPUT:', output)


if __name__ == '__main__':
    main()
