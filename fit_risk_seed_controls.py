"""Repeat a fixed probability architecture on frozen training/calibration data."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch
from torch import nn

from run_risk_calibration import arrays, assess, fit_platt, verify_live
from stage1_routing.risk_predictor import FEATURE_NAMES, ConditionalRiskNet, RiskPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('assessments', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    output = root / 'runs' / 'risk_seed_controls' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    train = json.loads((args.data / 'train.json').read_text(encoding='utf-8'))
    calibration = json.loads((args.data / 'calibration.json').read_text(encoding='utf-8'))
    x, y, available = arrays(train)
    x, y = x[available], y[available]
    mean, scale = x.mean(0), x.std(0).clamp_min(.05)
    cx, cy, cv = arrays(calibration)
    prior = float(cy[cv].mean())
    original_report = json.loads((args.data / 'report.json').read_text(encoding='utf-8'))
    original = torch.load(args.data / 'predictor.pt', map_location='cpu')
    files = ['fit_risk_seed_controls.py', 'run_risk_calibration.py', 'stage1_routing/risk_predictor.py',
             'stage1_routing/enhanced_routing_env.py', 'stage1_routing/experiment_protocol.py',
             'stage1_routing/budget_policies.py', 'stage1_routing/packet_route_simulator.py',
             'common/packet.py', 'common/__init__.py', 'stage1_routing/__init__.py']
    hashes = {}
    for file in files:
        target = output / 'source_snapshot' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / file, target)
        hashes[file] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output / 'manifest.json').write_text(json.dumps(dict(fit_seeds=[13, 29, 47], epochs=300,
        training_data_sha256=hashlib.sha256((args.data / 'train.json').read_bytes()).hexdigest(),
        calibration_data_sha256=hashlib.sha256((args.data / 'calibration.json').read_bytes()).hexdigest(),
        assessment_data_sha256={str(p): hashlib.sha256((p / 'validation.json').read_bytes()).hexdigest() for p in args.assessments},
        no_assessment_fitting=True, sources=hashes), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    records = []
    for seed in (13, 29, 47):
        torch.manual_seed(seed)
        net = ConditionalRiskNet()
        optimizer = torch.optim.Adam(net.parameters(), lr=.01, weight_decay=.001)
        for _ in range(300):
            loss = nn.functional.binary_cross_entropy_with_logits(net((x - mean) / scale), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite fit')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            z = net((cx[cv] - mean) / scale)
        slope, intercept = fit_platt(z, cy[cv])
        model_dir = output / f'seed_{seed}'
        model_dir.mkdir()
        path = model_dir / 'predictor.pt'
        torch.save(dict(weights=net.state_dict(), mean=mean, scale=scale, slope=slope, intercept=intercept,
                        feature_names=list(FEATURE_NAMES)), path)
        reproduction_error = max(float((value - original['weights'][key]).abs().max()) for key, value in net.state_dict().items()) if seed == 13 else None
        if seed == 13 and reproduction_error > 1e-6:
            raise AssertionError('Reference seed did not reproduce frozen fit')
        predictor = RiskPredictor(path)
        evaluations = []
        for directory in args.assessments:
            rows = json.loads((directory / 'validation.json').read_text(encoding='utf-8'))
            result = assess(rows, predictor, *original_report['proxy_calibration'], prior)
            profile = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))['profile']
            live = verify_live(profile, predictor, result)
            evaluations.append(dict(directory=str(directory), assessment=result, live_replays=len(live)))
            print('seed', seed, directory.name, result['policy_on_time'], flush=True)
        records.append(dict(fit_seed=seed, original_weight_max_error=reproduction_error, evaluations=evaluations))
    aggregates = []
    for directory in args.assessments:
        evaluations = [next(e['assessment'] for e in row['evaluations'] if e['directory'] == str(directory)) for row in records]
        rates = np.array([e['policy_on_time']['source_selector'] for e in evaluations])
        aggregates.append(dict(directory=str(directory), selector_mean=float(rates.mean()), selector_std=float(rates.std(ddof=1)),
                               all_seed_rates=rates.tolist(), fixed_controls=evaluations[0]['policy_on_time']))
    (output / 'report.json').write_text(json.dumps(dict(cases=records, aggregate=aggregates,
        note='Three predeclared fit seeds, fixed data/hyperparameters; no model chosen by assessment'), indent=2), encoding='utf-8')
    print('AGGREGATES:', aggregates, flush=True)
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
