import unittest

import networkx as nx

from stage1_routing.topology_diagnostics import path_structure


class TopologyDiagnosticTests(unittest.TestCase):
    def test_chain_has_mandatory_relays_and_edges(self):
        r = path_structure(nx.path_graph(4), 0, 3)
        self.assertEqual(r['node_disjoint_paths'], 1)
        self.assertEqual(r['mandatory_relay_nodes'], [1, 2])
        self.assertEqual(r['mandatory_edges'], [[0, 1], [1, 2], [2, 3]])
        self.assertEqual(r['bounded_candidate_count'], 1)
        self.assertFalse(r['candidate_count_truncated'])

    def test_diamond_has_two_independent_routes(self):
        r = path_structure(nx.Graph([(0, 1), (1, 3), (0, 2), (2, 3)]), 0, 3)
        self.assertEqual(r['node_disjoint_paths'], 2)
        self.assertEqual(r['edge_disjoint_paths'], 2)
        self.assertEqual(r['mandatory_relay_nodes'], [])
        self.assertEqual(r['mandatory_edges'], [])
        self.assertEqual(r['bounded_candidate_count'], 2)

    def test_shared_relay_without_shared_edge(self):
        graph = nx.Graph([(0, 1), (1, 3), (0, 2), (2, 3), (3, 4), (4, 6), (3, 5), (5, 6)])
        r = path_structure(graph, 0, 6)
        self.assertEqual(r['node_disjoint_paths'], 1)
        self.assertEqual(r['edge_disjoint_paths'], 2)
        self.assertEqual(r['mandatory_relay_nodes'], [3])
        self.assertEqual(r['mandatory_edges'], [])

    def test_side_branch_is_not_source_destination_bottleneck(self):
        graph = nx.cycle_graph(4)
        graph.add_edge(1, 4)
        r = path_structure(graph, 0, 2)
        self.assertEqual(r['mandatory_relay_nodes'], [])
        self.assertEqual(r['mandatory_edges'], [])

    def test_cap_and_hop_bound_are_reported(self):
        graph = nx.Graph([(0, 1), (1, 5), (0, 2), (2, 3), (3, 5)])
        self.assertEqual(path_structure(graph, 0, 5, extra_hops=0)['bounded_candidate_count'], 1)
        r = path_structure(graph, 0, 5, candidate_cap=1)
        self.assertEqual(r['bounded_candidate_count'], 1)
        self.assertTrue(r['candidate_count_truncated'])

    def test_disconnected_rejected(self):
        graph = nx.empty_graph(3)
        with self.assertRaises(ValueError):
            path_structure(graph, 0, 2)
