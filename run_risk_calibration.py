"""Training-only risk fitting, separate calibration, and fresh development assessment.

The source selector commits to one expert per packet. Counterfactual expert
outcomes share initial scenarios; a live replay checks the offline selection.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import random
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch
from torch import nn

from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.risk_predictor import (EXPERTS, FEATURE_NAMES, ConditionalRiskNet,
                                         RiskPredictor, SourceExpertSelector, local_risk_features)

ROOT = Path(__file__).resolve().parent
DEADLINES = (100., 200., 350., 600.)


class RecordingPolicy(LocalBaseline):
    def __init__(self, env, method):
        super().__init__(env, method)
        self.features = None
        self.first_forecast = None

    def select_action(self, obs, training=False):
        action = super().select_action(obs, training)
        if self.features is None and self.method in EXPERTS:
            self.features = local_risk_features(self.env, obs, self.last_decision, self.method).tolist()
            self.first_forecast = dict(self.last_decision)
        return action


def make_env(profile, seed):
    random.seed(seed)
    np.random.seed(seed)
    env = EnhancedRoutingEnv(dict(profile, require_connected_topology=seed % 2 == 0))
    env.reset()
    return env


def generate(profile, split, low, count, include_geo=False):
    rows = []
    for seed in range(low, low + count):
        env = make_env(profile, seed)
        snapshot = env.get_snapshot()
        for deadline in DEADLINES:
            for method in EXPERTS + (('geographic',) if include_geo else ()):
                env.load_snapshot(snapshot)
                policy = RecordingPolicy(env, method)
                packet = Packet(f'{seed}:{deadline}', seed, env.source, env.destination, 12000, deadline)
                result = PacketRouteSimulator(env, policy).route_packet(packet)
                rows.append(dict(split=split, seed=seed, connected_condition=seed % 2 == 0,
                                 deadline_ms=deadline, expert=method, features=policy.features,
                                 first_forecast=policy.first_forecast, on_time=result.on_time,
                                 reason=result.reason, path=result.path, delay_ms=result.total_delay_ms))
        if (seed - low + 1) % 20 == 0:
            print(split, 'scenarios', seed - low + 1, flush=True)
    return rows


def arrays(rows):
    available = np.array([r['features'] is not None for r in rows])
    x = np.asarray([r['features'] if r['features'] is not None else [0.] * len(FEATURE_NAMES) for r in rows], dtype=np.float32)
    y = np.asarray([r['on_time'] for r in rows], dtype=np.float32)
    if np.any(y[~available]):
        raise AssertionError('Packet without a routable decision cannot succeed')
    return torch.from_numpy(x), torch.from_numpy(y), available


def fit_platt(logits, labels):
    if len(labels) < 2 or labels.min() == labels.max():
        raise ValueError('Calibration needs both outcome classes')
    z = logits.detach()
    raw_slope = nn.Parameter(torch.tensor(.54132485))
    intercept = nn.Parameter(torch.tensor(0.))
    optimizer = torch.optim.Adam([raw_slope, intercept], lr=.03)
    for _ in range(300):
        loss = nn.functional.binary_cross_entropy_with_logits(nn.functional.softplus(raw_slope) * z + intercept, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return float(nn.functional.softplus(raw_slope).detach()), float(intercept.detach())


def scores(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    clipped = np.clip(p, 1e-6, 1. - 1e-6)
    ece = 0.
    for i in range(5):
        use = (p >= i / 5.) & (p < (i + 1) / 5. if i < 4 else p <= 1.)
        if use.any():
            ece += use.mean() * abs(p[use].mean() - y[use].mean())
    return dict(count=len(y), actual_rate=float(y.mean()), mean_prediction=float(p.mean()),
                brier=float(np.mean((p - y) ** 2)), log_loss=float(np.mean(-y * np.log(clipped) - (1. - y) * np.log(1. - clipped))),
                descriptive_ece_5bins=float(ece))


def assess(rows, predictor, proxy_slope, proxy_intercept, prior):
    probability_rows = [r for r in rows if r['expert'] in EXPERTS]
    x, y, available = arrays(probability_rows)
    proxy = np.array([r['first_forecast']['on_time_proxy'] if r['first_forecast'] else 0. for r in probability_rows])
    proxy_logit = np.log(np.clip(proxy, 1e-5, 1 - 1e-5) / (1 - np.clip(proxy, 1e-5, 1 - 1e-5)))
    calibrated_proxy = 1. / (1. + np.exp(-np.clip(proxy_slope * proxy_logit + proxy_intercept, -50., 50.)))
    conditional = predictor.predict(x.numpy())
    with torch.inference_mode():
        raw = torch.sigmoid(predictor.net((x - predictor.mean) / predictor.scale)).numpy()
    calibrated_proxy[~available] = conditional[~available] = raw[~available] = 0.
    probabilities = dict(proxy=proxy, constant_calibration_prior=np.full(len(y), prior),
                         platt_proxy=calibrated_proxy, conditional_raw=raw, conditional_calibrated=conditional)
    # No forecast exists before a first routable decision. Report these cases
    # separately instead of awarding a perfect post-hoc zero prediction.
    metrics = {name: scores(p[available], y.numpy()[available]) for name, p in probabilities.items()}
    groups = defaultdict(dict)
    for r in rows:
        groups[r['seed'], r['deadline_ms']][r['expert']] = r
    outcomes = {m: [] for m in EXPERTS}
    if any(r['expert'] == 'geographic' for r in rows):
        outcomes['geographic'] = []
    outcomes['source_selector'] = []
    outcomes['proxy_selector'] = []
    selections = []
    for (seed, deadline), group in groups.items():
        if not set(EXPERTS).issubset(group) or not set(group).issubset(set(EXPERTS) | {'geographic'}):
            raise ValueError('Unpaired experts')
        usable = [group[m]['features'] is not None for m in EXPERTS]
        if not all(usable) and any(usable):
            raise AssertionError('First routable decision must be shared across experts')
        ps = predictor.predict([group[m]['features'] for m in EXPERTS]) if all(usable) else np.zeros(len(EXPERTS))
        chosen = EXPERTS[int(np.argmax(ps))]
        proxy_values = [group[m]['first_forecast']['on_time_proxy'] if group[m]['first_forecast'] else 0. for m in EXPERTS]
        proxy_chosen = EXPERTS[int(np.argmax(proxy_values))]
        for method in EXPERTS:
            outcomes[method].append(float(group[method]['on_time']))
        if 'geographic' in outcomes:
            outcomes['geographic'].append(float(group['geographic']['on_time']))
        outcomes['source_selector'].append(float(group[chosen]['on_time']))
        outcomes['proxy_selector'].append(float(group[proxy_chosen]['on_time']))
        selections.append(dict(seed=seed, deadline_ms=deadline, expert=chosen,
                               forecast=float(max(ps)), on_time=group[chosen]['on_time'],
                               path=group[chosen]['path'], delay_ms=group[chosen]['delay_ms'],
                               proxy_expert=proxy_chosen, proxy_on_time=group[proxy_chosen]['on_time'],
                               proxy_path=group[proxy_chosen]['path'], proxy_delay_ms=group[proxy_chosen]['delay_ms']))
    return dict(probability_metrics=metrics, feature_available=int(available.sum()),
                no_decision_count=int((~available).sum()),
                policy_on_time={m: float(np.mean(v)) for m, v in outcomes.items()}, selections=selections)


def verify_live(profile, predictor, assessment):
    replays = []
    for chosen in assessment['selections'][:12]:
        env = make_env(profile, chosen['seed'])
        packet = Packet(f"{chosen['seed']}:{chosen['deadline_ms']}", chosen['seed'], env.source, env.destination,
                        12000, chosen['deadline_ms'])
        actual = PacketRouteSimulator(env, SourceExpertSelector(env, predictor)).route_packet(packet)
        if actual.path != chosen['path'] or actual.on_time != chosen['on_time'] or not np.isclose(actual.total_delay_ms, chosen['delay_ms']):
            raise AssertionError('Offline source selection disagrees with live replay')
        replays.append(dict(seed=chosen['seed'], deadline_ms=chosen['deadline_ms'], matched=True))
    return replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-scenarios', type=int, default=160)
    parser.add_argument('--calibration-scenarios', type=int, default=40)
    parser.add_argument('--validation-scenarios', type=int, default=50)
    parser.add_argument('--validation-seed-base', type=int, default=110000)
    parser.add_argument('--assess-only', type=Path, help='Assess a frozen predictor without fitting')
    args = parser.parse_args()
    if not all(2 <= n <= 1000 for n in (args.train_scenarios, args.calibration_scenarios, args.validation_scenarios)):
        parser.error('Scenario counts must be in [2,1000]')
    if args.validation_seed_base < 100000 or args.validation_seed_base + args.validation_scenarios > 200000:
        parser.error('Development assessment must remain in validation range')
    ranges = dict(train=(1000, args.train_scenarios), calibration=(60000, args.calibration_scenarios),
                  validation=(args.validation_seed_base, args.validation_scenarios))
    if args.assess_only:
        ranges = {'validation': ranges['validation']}
    if any(set(range(a, a+n)) & set(range(b, b+m)) for i, (a,n) in enumerate(ranges.values()) for b,m in list(ranges.values())[i+1:]):
        raise AssertionError('Overlapping scenario partitions')
    profile = json.loads((ROOT / 'configs/research_v4.json').read_text(encoding='utf-8'))
    output = ROOT / 'runs' / 'risk_calibration_v1' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['run_risk_calibration.py', 'stage1_routing/risk_predictor.py', 'stage1_routing/budget_policies.py',
             'stage1_routing/enhanced_routing_env.py', 'stage1_routing/experiment_protocol.py',
             'stage1_routing/packet_route_simulator.py', 'common/packet.py', 'configs/research_v4.json',
             'stage1_routing/__init__.py', 'common/__init__.py']
    hashes = {}
    for file in files:
        destination = output / 'source_snapshot' / file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / file, destination)
        hashes[file] = hashlib.sha256(destination.read_bytes()).hexdigest()
    (output / 'manifest.json').write_text(json.dumps(dict(profile=profile, ranges=ranges,
        deadlines=DEADLINES, experts=EXPERTS, feature_names=FEATURE_NAMES, fit_seed=13,
        simulation_revision='research_v4', validation_only=True, python=__import__('sys').version,
        torch=torch.__version__, numpy=np.__version__, source_sha256=hashes,
        frozen_predictor=None if not args.assess_only else str(args.assess_only.resolve()),
        frozen_predictor_sha256=None if not args.assess_only else hashlib.sha256((args.assess_only / 'predictor.pt').read_bytes()).hexdigest()), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    data = {}
    for split, (low, count) in ranges.items():
        data[split] = generate(profile, split, low, count, include_geo=split == 'validation')
        (output / (split + '.json')).write_text(json.dumps(data[split]), encoding='utf-8')
        print('generated', split, len(data[split]), flush=True)
    torch.set_num_threads(2)
    if args.assess_only:
        frozen = json.loads((args.assess_only / 'report.json').read_text(encoding='utf-8'))
        calibration = json.loads((args.assess_only / 'calibration.json').read_text(encoding='utf-8'))
        prior = float(np.mean([r['on_time'] for r in calibration if r['features'] is not None]))
        predictor = RiskPredictor(args.assess_only / 'predictor.pt')
        result = assess(data['validation'], predictor, *frozen['proxy_calibration'], prior)
        replays = verify_live(profile, predictor, result)
        (output / 'report.json').write_text(json.dumps(dict(results={'validation': result},
            live_replays=replays, constant_prior_from_calibration=prior, frozen_model=True,
            note='No fitting; development replication with geographic and constant-prior controls'), indent=2), encoding='utf-8')
        print('VALIDATION PROBABILITIES:', result['probability_metrics'], flush=True)
        print('VALIDATION POLICIES:', result['policy_on_time'], flush=True)
        print('LIVE REPLAYS:', len(replays), flush=True)
        print('COMPLETE:', output, flush=True)
        return
    torch.manual_seed(13)
    x, y, valid = arrays(data['train'])
    x, y = x[valid], y[valid]
    if y.min() == y.max():
        raise ValueError('Training requires both outcome classes')
    mean, scale = x.mean(0), x.std(0).clamp_min(.05)
    net = ConditionalRiskNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=.01, weight_decay=.001)
    losses = []
    for epoch in range(300):
        loss = nn.functional.binary_cross_entropy_with_logits(net((x - mean) / scale), y)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite model loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    cx, cy, cv = arrays(data['calibration'])
    with torch.no_grad():
        logits = net((cx[cv] - mean) / scale)
    slope, intercept = fit_platt(logits, cy[cv])
    cp = torch.tensor([r['first_forecast']['on_time_proxy'] for r in data['calibration'] if r['features'] is not None]).clamp(1e-5, 1-1e-5)
    proxy_slope, proxy_intercept = fit_platt(torch.logit(cp), cy[cv])
    torch.save(dict(weights=net.state_dict(), mean=mean, scale=scale, slope=slope, intercept=intercept,
                    feature_names=list(FEATURE_NAMES)), output / 'predictor.pt')
    predictor = RiskPredictor(output / 'predictor.pt')
    prior = float(cy[cv].mean())
    result = {split: assess(rows, predictor, proxy_slope, proxy_intercept, prior) for split, rows in data.items()}
    # Verify source-selection counterfactual results by actual end-to-end replay.
    replays = verify_live(profile, predictor, result['validation'])
    report = dict(results=result, training_losses=losses, proxy_calibration=[proxy_slope, proxy_intercept],
                  live_replays=replays, note='Pilot source expert selection; no per-hop learning or superiority claim; inference cost not charged to clock')
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('VALIDATION PROBABILITIES:', result['validation']['probability_metrics'], flush=True)
    print('VALIDATION POLICIES:', result['validation']['policy_on_time'], flush=True)
    print('LIVE REPLAYS:', len(replays), flush=True)
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
