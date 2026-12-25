"""Audit frozen-policy load diagnostics and pair by topology, not packet."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_concurrent_report import audit_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reference', type=Path, help='Earlier pilot used solely to verify frozen checkpoints/profile')
    args = parser.parse_args()
    path = args.directory/'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    if args.reference:
        previous = json.loads((args.reference/'manifest.json').read_text(encoding='utf-8'))
        if manifest['profile'] != previous['profile']:
            raise AssertionError('Scenario profile changed after pilot')
        for method, digest in manifest['checkpoint_sha256'].items():
            if previous['checkpoint_sha256'][method] != digest:
                raise AssertionError('Checkpoint changed after pilot')
    for case in report['cases']:
        audit_case(case)
    methods = sorted({c['method'] for c in report['cases']})
    seeds = sorted({c['seed'] for c in report['cases']})
    expected = {(s,p,d,m) for s in seeds for p in manifest['periods_ms'] for d in manifest['deadlines_ms'] for m in methods}
    indexed = {(c['seed'],c['period_ms'],c['deadline_ms'],c['method']):c for c in report['cases']}
    if set(indexed) != expected or len(indexed) != len(report['cases']) or len(seeds) != manifest['scenarios']:
        raise AssertionError('Missing or duplicated planned load cells')
    rates, costs, delays = {}, {}, {}
    for method in methods:
        rates[method], costs[method], delays[method] = {}, {}, {}
        for seed in seeds:
            rows = [r for c in report['cases'] if c['method']==method and c['seed']==seed for r in c['packets']]
            if len(rows) != len(manifest['periods_ms'])*len(manifest['deadlines_ms'])*manifest['packets_per_case']:
                raise AssertionError('Missing original packets')
            rates[method][seed] = float(np.mean([r['on_time'] for r in rows]))
            costs[method][seed] = float(np.mean([r['transmission_attempts'] for r in rows]))
            good = [r['total_delay_ms'] for r in rows if r['on_time']]
            delays[method][seed] = good
    guided = [m for m in methods if m.startswith('guided_seed_')]
    rng = np.random.default_rng(32017)
    comparisons = []
    if guided:
        candidate = {s:float(np.mean([rates[m][s] for m in guided])) for s in seeds}
        for control in ('geographic','speed_max','local_teacher'):
            delta = np.asarray([candidate[s]-rates[control][s] for s in seeds])
            draws = delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
            comparisons.append(dict(candidate='fixed_two_initialization_mean',reference=control,
                scenarios=len(seeds),on_time_delta=float(delta.mean()),
                exploratory_ci95=np.quantile(draws,[.025,.975]).tolist()))
    summary = []
    for method in methods:
        good = [t for s in seeds for t in delays[method][s]]
        summary.append(dict(method=method,on_time_rate=float(np.mean(list(rates[method].values()))),
            attempts_per_packet=float(np.mean(list(costs[method].values()))),
            delivered_delay_ms=None if not good else float(np.mean(good))))
    result = dict(summary=summary,scenario_paired=comparisons,
        cases=len(report['cases']),packets=sum(len(c['packets']) for c in report['cases']),
        services=sum(len(c['services']) for c in report['cases']),audit_passed=True,
        frozen_reference_verified=bool(args.reference),
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Short development streams; bootstrap topology clusters for fixed trained initializations, not population of training seeds. No multiplicity correction; not formal test evidence.')
    (args.directory/'paired_analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
