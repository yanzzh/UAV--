"""Audit emitted event traces independently of the scheduling implementation."""
import argparse
import json
from pathlib import Path


def audit_case(case):
    resources = {}
    for service in case['services']:
        if service['end_ms'] < service['start_ms'] or service['result'] is None:
            raise AssertionError('Incomplete or reversed service')
        for node in {service['sender'], service['receiver']}:
            resources.setdefault(node, []).append(service)
    for node, services in resources.items():
        services.sort(key=lambda s: (s['start_ms'], s['end_ms']))
        for first, second in zip(services, services[1:]):
            if second['start_ms'] < first['end_ms'] - 1e-8:
                raise AssertionError(f'Overlapping half-duplex service at node {node}')
    for packet in case['packets']:
        if not 0 <= packet['waiting_ms'] <= packet['total_delay_ms'] + 1e-8:
            raise AssertionError('Queue wait exceeds lifetime')
        if packet['total_delay_ms'] > packet['deadline_ms'] + 1e-8:
            raise AssertionError('Packet exceeded strict deadline')
        if packet['transmission_attempts'] != len(packet['trace']):
            raise AssertionError('Attempt count and service trace disagree')
        if packet['on_time'] != (packet['reason'] == 'success'):
            raise AssertionError('Inconsistent delivery indicator')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    for case in report['cases']:
        audit_case(case)
    print(f'PASS: {len(report["cases"])} cases, '
          f'{sum(len(c["packets"]) for c in report["cases"])} packets, '
          f'{sum(len(c["services"]) for c in report["cases"])} service intervals')


if __name__ == '__main__':
    main()
