"""Verify archived connected graph structure with independent min-cut checks."""
import argparse
import hashlib
import json
from pathlib import Path

import networkx as nx


def audit(report):
    accepted, paths = 0, 0
    for row in report['scenarios']:
        if not 1 <= row['attempts'] <= report['manifest']['max_attempts']:
            raise AssertionError('Invalid generation attempts')
        if not row['accepted']:
            if row['attempts'] != report['manifest']['max_attempts']:
                raise AssertionError('Unexplained early generation failure')
            continue
        graph = nx.Graph()
        graph.add_nodes_from(range(row['num_nodes']))
        graph.add_edges_from(row['edges'])
        source, destination = row['source'], row['destination']
        if not nx.has_path(graph, source, destination):
            raise AssertionError('Accepted disconnected graph')
        if len(nx.minimum_node_cut(graph, source, destination)) != row['node_disjoint_paths']:
            raise AssertionError('Node cut disagrees with path packing')
        if len(nx.minimum_edge_cut(graph, source, destination)) != row['edge_disjoint_paths']:
            raise AssertionError('Edge cut disagrees with path packing')
        if bool(row['mandatory_relay_nodes']) != (row['node_disjoint_paths'] == 1):
            raise AssertionError('Missing mandatory relay')
        if bool(row['mandatory_edges']) != (row['edge_disjoint_paths'] == 1):
            raise AssertionError('Missing mandatory edge')
        for node in row['mandatory_relay_nodes']:
            reduced = graph.copy()
            reduced.remove_node(node)
            if nx.has_path(reduced, source, destination):
                raise AssertionError('Reported relay is not mandatory')
        if len(row['candidate_paths']) != row['bounded_candidate_count'] or len({tuple(p) for p in row['candidate_paths']}) != len(row['candidate_paths']):
            raise AssertionError('Candidate count or uniqueness mismatch')
        if row['candidate_count_truncated'] and row['bounded_candidate_count'] != row['candidate_cap']:
            raise AssertionError('Invalid truncated count')
        for path in row['candidate_paths']:
            if path[0] != source or path[-1] != destination or len(path) != len(set(path)):
                raise AssertionError('Invalid simple candidate path')
            if len(path)-1 > row['shortest_hops']+row['candidate_extra_hops'] or not all(graph.has_edge(u,v) for u,v in zip(path,path[1:])):
                raise AssertionError('Invalid candidate hop bound or edge')
            paths += 1
        accepted += 1
    for summary in report['summary']:
        group = [r for r in report['scenarios'] if r['num_nodes'] == summary['num_nodes']]
        if summary['requested'] != len(group) or summary['accepted'] != sum(r['accepted'] for r in group):
            raise AssertionError('Summary count mismatch')
    return dict(accepted_graphs=accepted, archived_candidates=paths, audit_passed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.report.read_text(encoding='utf-8')))
    result.update(report_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
                  auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.report.parent/'audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
