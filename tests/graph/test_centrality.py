# Licensed under the Apache License, Version 2.0 (the "License"); you may
# not use this file except in compliance with the License. You may obtain
# a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations
# under the License.

import math
import unittest

import rustworkx
import networkx as nx


class TestCentralityGraph(unittest.TestCase):
    def setUp(self):
        self.graph = rustworkx.PyGraph()
        self.a = self.graph.add_node("A")
        self.b = self.graph.add_node("B")
        self.c = self.graph.add_node("C")
        self.d = self.graph.add_node("D")
        edge_list = [
            (self.a, self.b, 1),
            (self.b, self.c, 1),
            (self.c, self.d, 1),
        ]
        self.graph.add_edges_from(edge_list)

    def test_betweenness_centrality(self):
        betweenness = rustworkx.graph_betweenness_centrality(self.graph)
        expected = {
            0: 0.0,
            1: 0.6666666666666666,
            2: 0.6666666666666666,
            3: 0.0,
        }
        self.assertEqual(expected, betweenness)

    def test_betweenness_centrality_endpoints(self):
        betweenness = rustworkx.graph_betweenness_centrality(self.graph, endpoints=True)
        expected = {
            0: 0.5,
            1: 0.8333333333333333,
            2: 0.8333333333333333,
            3: 0.5,
        }
        self.assertEqual(expected, betweenness)

    def test_betweenness_centrality_unnormalized(self):
        betweenness = rustworkx.graph_betweenness_centrality(
            self.graph, endpoints=False, normalized=False
        )
        expected = {0: 0.0, 1: 2.0, 2: 2.0, 3: 0.0}
        self.assertEqual(expected, betweenness)


class TestCentralityGraphDeletedNode(unittest.TestCase):
    def setUp(self):
        self.graph = rustworkx.PyGraph()
        self.a = self.graph.add_node("A")
        self.b = self.graph.add_node("B")
        self.c = self.graph.add_node("C")
        c0 = self.graph.add_node("C0")
        self.d = self.graph.add_node("D")
        edge_list = [
            (self.a, self.b, 1),
            (self.b, self.c, 1),
            (self.c, self.d, 1),
        ]
        self.graph.add_edges_from(edge_list)
        self.graph.remove_node(c0)

    def test_betweenness_centrality(self):
        betweenness = rustworkx.graph_betweenness_centrality(self.graph)
        expected = {
            0: 0.0,
            1: 0.6666666666666666,
            2: 0.6666666666666666,
            4: 0.0,
        }
        self.assertEqual(expected, betweenness)

    def test_betweenness_centrality_endpoints(self):
        betweenness = rustworkx.graph_betweenness_centrality(self.graph, endpoints=True)
        expected = {
            0: 0.5,
            1: 0.8333333333333333,
            2: 0.8333333333333333,
            4: 0.5,
        }
        self.assertEqual(expected, betweenness)

    def test_betweenness_centrality_unnormalized(self):
        betweenness = rustworkx.graph_betweenness_centrality(
            self.graph, endpoints=False, normalized=False
        )
        expected = {0: 0.0, 1: 2.0, 2: 2.0, 4: 0.0}
        self.assertEqual(expected, betweenness)

    def test_closeness_centrality(self):
        closeness = rustworkx.graph_closeness_centrality(self.graph)
        expected = {0: 0.5, 1: 0.75, 2: 0.75, 4: 0.5}
        self.assertEqual(expected, closeness)

    def test_closeness_centrality_parallel(self):
        closeness = rustworkx.graph_closeness_centrality(
            self.graph, parallel_threshold=1
        )  # force parallelism
        expected = {0: 0.5, 1: 0.75, 2: 0.75, 4: 0.5}
        self.assertEqual(expected, closeness)

    def test_closeness_centrality_wf_improved(self):
        closeness = rustworkx.graph_closeness_centrality(self.graph, wf_improved=False)
        expected = {0: 0.5, 1: 0.75, 2: 0.75, 4: 0.5}
        self.assertEqual(expected, closeness)

    def test_closeness_weighted_with_default_weight(self):
        for parallel_threshold in [1, 200]:
            with self.subTest(parallel_threshold=parallel_threshold):
                closeness = rustworkx.closeness_centrality(self.graph, parallel_threshold=1)
                weighted_closeness = rustworkx.newman_weighted_closeness_centrality(
                    self.graph, default_weight=1.0, parallel_threshold=1
                )
                self.assertEqual(closeness, weighted_closeness)


class TestNewmanWeightedClosenessCentralityGraph(unittest.TestCase):
    # Reference values are exact to ~1e-16; 1e-6 allows for FP ordering and
    # architecture differences while still catching real regressions.
    def test_default_weight_matches_closeness_centrality(self):
        graph = rustworkx.generators.path_graph(7)
        for wf_improved in [True, False]:
            for parallel_threshold in [1, 200]:
                with self.subTest(
                    wf_improved=wf_improved,
                    parallel_threshold=parallel_threshold,
                ):
                    expected = rustworkx.graph_closeness_centrality(graph, wf_improved=wf_improved)
                    result = rustworkx.newman_weighted_closeness_centrality(
                        graph,
                        wf_improved=wf_improved,
                        parallel_threshold=parallel_threshold,
                    )
                    self.assertEqual(dict(expected), dict(result))

    def test_weight_fn_none_uses_default_weight(self):
        graph = rustworkx.PyGraph()
        graph.add_nodes_from(range(4))
        graph.add_edges_from([(0, 1, "a"), (1, 2, "b"), (2, 3, "c")])
        result = rustworkx.newman_weighted_closeness_centrality(graph, default_weight=2.0)
        expected = rustworkx.newman_weighted_closeness_centrality(graph, weight_fn=lambda _: 2.0)
        self.assertEqual(dict(expected), dict(result))

    def test_weighted_small_graph(self):
        graph = rustworkx.PyGraph()
        graph.add_nodes_from(range(4))
        graph.add_edges_from([(0, 1, 0.7), (1, 2, 0.2), (2, 3, 0.5)])
        expected = {
            0: 0.1842105263157895,
            1: 0.22340425531914895,
            2: 0.22340425531914895,
            3: 0.17213114754098358,
        }
        for parallel_threshold in [1, 200]:
            with self.subTest(parallel_threshold=parallel_threshold):
                result = rustworkx.newman_weighted_closeness_centrality(
                    graph,
                    weight_fn=lambda weight: weight,
                    wf_improved=False,
                    parallel_threshold=parallel_threshold,
                )
                for node, value in expected.items():
                    self.assertAlmostEqual(value, result[node], delta=1e-6)

    def test_weighted_two_connected_components(self):
        graph = rustworkx.PyGraph()
        graph.add_nodes_from(range(8))
        graph.add_edges_from(
            [
                (0, 1, 1.0),
                (1, 2, 0.5),
                (2, 3, 0.25),
                (4, 5, 1.0),
                (5, 6, 0.5),
                (6, 7, 0.25),
            ]
        )
        expected_not_improved = {
            0: 0.2727272727272727,
            1: 0.3333333333333333,
            2: 0.3333333333333333,
            3: 0.17647058823529413,
            4: 0.2727272727272727,
            5: 0.3333333333333333,
            6: 0.3333333333333333,
            7: 0.17647058823529413,
        }
        expected_improved = {
            0: 0.11688311688311688,
            1: 0.14285714285714285,
            2: 0.14285714285714285,
            3: 0.07563025210084033,
            4: 0.11688311688311688,
            5: 0.14285714285714285,
            6: 0.14285714285714285,
            7: 0.07563025210084033,
        }
        for wf_improved, expected in [
            (False, expected_not_improved),
            (True, expected_improved),
        ]:
            with self.subTest(wf_improved=wf_improved):
                result = rustworkx.newman_weighted_closeness_centrality(
                    graph,
                    weight_fn=lambda weight: weight,
                    wf_improved=wf_improved,
                )
                for node, value in expected.items():
                    self.assertAlmostEqual(value, result[node], delta=1e-6)


class TestEigenvectorCentrality(unittest.TestCase):
    def test_complete_graph(self):
        graph = rustworkx.generators.mesh_graph(5)
        centrality = rustworkx.eigenvector_centrality(graph)
        expected_value = math.sqrt(1.0 / 5.0)
        for value in centrality.values():
            self.assertAlmostEqual(value, expected_value)

    def test_path_graph(self):
        graph = rustworkx.generators.path_graph(3)
        centrality = rustworkx.eigenvector_centrality(graph)
        expected = [0.5, 0.7071, 0.5]
        for k, v in centrality.items():
            self.assertAlmostEqual(v, expected[k], 4)

    def test_no_convergence(self):
        graph = rustworkx.PyGraph()
        with self.assertRaises(rustworkx.FailedToConverge):
            rustworkx.eigenvector_centrality(graph, max_iter=0)


class TestKatzCentrality(unittest.TestCase):
    def test_complete_graph(self):
        graph = rustworkx.generators.complete_graph(5)
        centrality = rustworkx.graph_katz_centrality(graph)
        expected_value = math.sqrt(1.0 / 5.0)
        for value in centrality.values():
            self.assertAlmostEqual(value, expected_value, delta=1e-4)

    def test_no_convergence(self):
        graph = rustworkx.generators.complete_graph(5)
        with self.assertRaises(rustworkx.FailedToConverge):
            rustworkx.katz_centrality(graph, max_iter=0)

    def test_beta_scalar(self):
        graph = rustworkx.generators.generalized_petersen_graph(5, 2)
        expected_value = 0.31622776601683794

        centrality = rustworkx.katz_centrality(graph, alpha=0.1, beta=0.1, tol=1e-8)

        for value in centrality.values():
            self.assertAlmostEqual(value, expected_value, delta=1e-4)

    def test_beta_dictionary(self):
        rx_graph = rustworkx.generators.generalized_petersen_graph(5, 2)
        beta = {i: 0.1 * i**2 for i in range(10)}

        rx_centrality = rustworkx.katz_centrality(rx_graph, alpha=0.25, beta=beta)

        nx_graph = nx.Graph()
        nx_graph.add_edges_from(rx_graph.edge_list())
        nx_centrality = nx.katz_centrality(nx_graph, alpha=0.25, beta=beta)

        for key in rx_centrality.keys():
            self.assertAlmostEqual(rx_centrality[key], nx_centrality[key], delta=1e-4)

    def test_beta_incomplete(self):
        graph = rustworkx.generators.generalized_petersen_graph(5, 2)
        with self.assertRaises(ValueError):
            rustworkx.katz_centrality(graph, beta={0: 0.25})


class TestEdgeBetweennessCentrality(unittest.TestCase):
    def test_complete_graph(self):
        graph = rustworkx.generators.mesh_graph(5)
        centrality = rustworkx.edge_betweenness_centrality(graph)
        for value in centrality.values():
            self.assertAlmostEqual(value, 0.1)

    def test_path_graph(self):
        graph = rustworkx.generators.path_graph(5)
        centrality = rustworkx.edge_betweenness_centrality(graph)
        expected = {0: 0.4, 1: 0.6, 2: 0.6, 3: 0.4}
        for k, v in centrality.items():
            self.assertAlmostEqual(v, expected[k])

    def test_cycle_graph(self):
        graph = rustworkx.generators.cycle_graph(5)
        centrality = rustworkx.edge_betweenness_centrality(graph)
        for k, v in centrality.items():
            self.assertAlmostEqual(v, 0.3)

    def test_tree_unnormalized(self):
        graph = rustworkx.generators.full_rary_tree(2, 7)
        centrality = rustworkx.edge_betweenness_centrality(graph, normalized=False)
        expected = {0: 12.0, 1: 12.0, 2: 6.0, 3: 6.0, 4: 6.0, 5: 6.0}
        for k, v in centrality.items():
            self.assertAlmostEqual(v, expected[k])

    def test_path_graph_unnormalized(self):
        graph = rustworkx.generators.path_graph(5)
        centrality = rustworkx.edge_betweenness_centrality(graph, normalized=False)
        expected = {0: 4.0, 1: 6.0, 2: 6.0, 3: 4.0}
        for k, v in centrality.items():
            self.assertAlmostEqual(v, expected[k])

    def test_custom_graph_unnormalized(self):
        graph = rustworkx.PyGraph()
        graph.add_nodes_from(range(10))
        graph.add_edges_from(
            [
                (0, 1, 1),
                (0, 2, 1),
                (0, 3, 1),
                (0, 4, 1),
                (3, 5, 1),
                (4, 6, 1),
                (5, 7, 1),
                (6, 8, 1),
                (7, 8, 1),
                (8, 9, 1),
            ]
        )
        centrality = rustworkx.edge_betweenness_centrality(graph, normalized=False)
        expected = {0: 9, 1: 9, 2: 12, 3: 15, 4: 11, 5: 14, 6: 10, 7: 13, 8: 9, 9: 9}
        for k, v in centrality.items():
            self.assertAlmostEqual(v, expected[k])


class TestGraphDegreeCentrality(unittest.TestCase):
    def setUp(self):
        self.graph = rustworkx.PyGraph()
        self.a = self.graph.add_node("A")
        self.b = self.graph.add_node("B")
        self.c = self.graph.add_node("C")
        self.d = self.graph.add_node("D")
        edge_list = [
            (self.a, self.b, 1),
            (self.b, self.c, 1),
            (self.c, self.d, 1),
        ]
        self.graph.add_edges_from(edge_list)

    def test_degree_centrality(self):
        centrality = rustworkx.degree_centrality(self.graph)
        expected = {
            0: 1 / 3,  # Node A has 1 edge, normalized by (n-1) = 3
            1: 2 / 3,  # Node B has 2 edges
            2: 2 / 3,  # Node C has 2 edges
            3: 1 / 3,  # Node D has 1 edge
        }
        self.assertEqual(expected, centrality)

    def test_degree_centrality_complete_graph(self):
        graph = rustworkx.generators.complete_graph(5)
        centrality = rustworkx.degree_centrality(graph)
        expected = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
        self.assertEqual(expected, centrality)

    def test_degree_centrality_star_graph(self):
        graph = rustworkx.generators.star_graph(5)
        centrality = rustworkx.degree_centrality(graph)
        expected = {0: 1.0, 1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
        self.assertEqual(expected, centrality)

    def test_degree_centrality_empty_graph(self):
        graph = rustworkx.PyGraph()
        centrality = rustworkx.degree_centrality(graph)
        expected = {}
        self.assertEqual(expected, centrality)

    def test_degree_centrality_multigraph(self):
        graph = rustworkx.PyGraph()
        a = graph.add_node("A")
        b = graph.add_node("B")
        c = graph.add_node("C")
        edge_list = [
            (a, b, 1),  # First edge between A-B
            (a, b, 2),  # Second edge between A-B (parallel edge)
            (b, c, 1),  # Edge between B-C
        ]
        graph.add_edges_from(edge_list)

        centrality = rustworkx.degree_centrality(graph)
        expected = {
            0: 1.0,  # Node A has 2 edges (counting parallel edges), normalized by (n-1) = 2
            1: 1.5,  # Node B has 3 edges total (2 to A, 1 to C)
            2: 0.5,  # Node C has 1 edge
        }
        self.assertEqual(expected, dict(centrality))


class TestGroupDegreeCentralityGraph(unittest.TestCase):
    def test_path_graph(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.graph_group_degree_centrality(graph, [0, 1])
        self.assertAlmostEqual(result, 1.0 / 3.0)

    def test_complete_graph(self):
        graph = rustworkx.generators.complete_graph(4)
        result = rustworkx.graph_group_degree_centrality(graph, [0])
        self.assertAlmostEqual(result, 1.0)

    def test_single_node_group(self):
        graph = rustworkx.generators.path_graph(3)
        result = rustworkx.graph_group_degree_centrality(graph, [1])
        self.assertAlmostEqual(result, 1.0)

    def test_dispatch(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.group_degree_centrality(graph, [0, 1])
        self.assertAlmostEqual(result, 1.0 / 3.0)

    def test_invalid_node(self):
        graph = rustworkx.generators.path_graph(3)
        with self.assertRaises(ValueError):
            rustworkx.graph_group_degree_centrality(graph, [10])


class TestGroupClosenessCentralityGraph(unittest.TestCase):
    def test_path_graph(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.graph_group_closeness_centrality(graph, [0, 1])
        self.assertAlmostEqual(result, 0.5)

    def test_star_center(self):
        graph = rustworkx.PyGraph()
        center = graph.add_node("center")
        for _ in range(4):
            leaf = graph.add_node("leaf")
            graph.add_edge(center, leaf, None)
        result = rustworkx.graph_group_closeness_centrality(graph, [center])
        self.assertAlmostEqual(result, 1.0)

    def test_dispatch(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.group_closeness_centrality(graph, [0, 1])
        self.assertAlmostEqual(result, 0.5)

    def test_invalid_node(self):
        graph = rustworkx.generators.path_graph(3)
        with self.assertRaises(ValueError):
            rustworkx.graph_group_closeness_centrality(graph, [10])


class TestGroupBetweennessCentralityGraph(unittest.TestCase):
    def test_path_center(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.graph_group_betweenness_centrality(graph, [2], normalized=False)
        self.assertAlmostEqual(result, 4.0)

    def test_path_center_parallel(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.graph_group_betweenness_centrality(
            graph, [2], normalized=False, parallel_threshold=1
        )
        self.assertAlmostEqual(result, 4.0)

    def test_path_center_normalized(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.graph_group_betweenness_centrality(graph, [2], normalized=True)
        self.assertAlmostEqual(result, 2.0 / 3.0)

    def test_star_center(self):
        graph = rustworkx.PyGraph()
        center = graph.add_node("center")
        for _ in range(4):
            leaf = graph.add_node("leaf")
            graph.add_edge(center, leaf, None)
        result = rustworkx.graph_group_betweenness_centrality(graph, [center], normalized=False)
        self.assertAlmostEqual(result, 6.0)

    def test_empty_group(self):
        graph = rustworkx.generators.path_graph(3)
        result = rustworkx.graph_group_betweenness_centrality(graph, [], normalized=False)
        self.assertAlmostEqual(result, 0.0)

    def test_dispatch(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.group_betweenness_centrality(graph, [2])
        self.assertAlmostEqual(result, 2.0 / 3.0)

    def test_dispatch_parallel(self):
        graph = rustworkx.generators.path_graph(5)
        result = rustworkx.group_betweenness_centrality(graph, [2], parallel_threshold=1)
        self.assertAlmostEqual(result, 2.0 / 3.0)

    def test_invalid_node(self):
        graph = rustworkx.generators.path_graph(3)
        with self.assertRaises(ValueError):
            rustworkx.graph_group_betweenness_centrality(graph, [10])


class TestGroupCentralityExpectedValuesGraph(unittest.TestCase):
    """Test group centrality against known expected values.

    Expected values were obtained with NetworkX 3.6.1:
        import networkx as nx
        nx.group_degree_centrality(g, group)
        nx.group_closeness_centrality(g, group)
        nx.group_betweenness_centrality(g, [group])[0]  # normalized=True
    """

    def test_degree_path_graph(self):
        # obtained with: g = nx.path_graph(5)
        graph = rustworkx.generators.path_graph(5)
        cases = {
            (0,): 0.25,
            (2,): 0.5,
            (0, 1): 1 / 3,
            (1, 3): 1.0,
            (0, 2, 4): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_degree_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_degree_complete_graph(self):
        # obtained with: g = nx.complete_graph(6)
        graph = rustworkx.generators.complete_graph(6)
        cases = {
            (0,): 1.0,
            (0, 1): 1.0,
            (0, 2, 4): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_degree_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_degree_cycle_graph(self):
        # obtained with: g = nx.cycle_graph(8)
        graph = rustworkx.generators.cycle_graph(8)
        cases = {
            (0,): 2 / 7,
            (0, 4): 2 / 3,
            (0, 2, 4, 6): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_degree_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_closeness_path_graph(self):
        # obtained with: g = nx.path_graph(5)
        graph = rustworkx.generators.path_graph(5)
        cases = {
            (0,): 0.4,
            (2,): 2 / 3,
            (0, 1): 0.5,
            (1, 3): 1.0,
            (0, 2, 4): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_closeness_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_closeness_complete_graph(self):
        # obtained with: g = nx.complete_graph(6)
        graph = rustworkx.generators.complete_graph(6)
        cases = {
            (0,): 1.0,
            (0, 1): 1.0,
            (0, 2, 4): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_closeness_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_closeness_cycle_graph(self):
        # obtained with: g = nx.cycle_graph(8)
        graph = rustworkx.generators.cycle_graph(8)
        cases = {
            (0,): 0.4375,
            (0, 4): 0.75,
            (0, 2, 4, 6): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_closeness_centrality(graph, list(group))
            self.assertAlmostEqual(result, expected, places=10)

    def test_betweenness_path_graph(self):
        # obtained with: g = nx.path_graph(5)
        graph = rustworkx.generators.path_graph(5)
        cases = {
            (2,): 2 / 3,
            (1, 3): 1.0,
            (0, 4): 0.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_betweenness_centrality(
                graph, list(group), normalized=True
            )
            self.assertAlmostEqual(result, expected, places=10)

    def test_betweenness_complete_graph(self):
        # obtained with: g = nx.complete_graph(6)
        graph = rustworkx.generators.complete_graph(6)
        cases = {
            (0,): 0.0,
            (0, 1): 0.0,
            (0, 2, 4): 0.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_betweenness_centrality(
                graph, list(group), normalized=True
            )
            self.assertAlmostEqual(result, expected, places=10)

    def test_betweenness_star_graph(self):
        # obtained with: g = nx.star_graph(4)
        graph = rustworkx.generators.star_graph(5)
        cases = {
            (0,): 1.0,
            (1,): 0.0,
            (0, 1): 1.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_betweenness_centrality(
                graph, list(group), normalized=True
            )
            self.assertAlmostEqual(result, expected, places=10)

    def test_betweenness_barbell_graph(self):
        # obtained with: g = nx.barbell_graph(4, 1)
        # barbell(4,1): two K4 cliques connected by a path of length 1
        # nodes 0-3 = left clique, 4 = bridge, 5-8 = right clique
        graph = rustworkx.PyGraph()
        for _ in range(9):
            graph.add_node(None)
        for i in range(4):
            for j in range(i + 1, 4):
                graph.add_edge(i, j, None)
        for i in range(5, 9):
            for j in range(i + 1, 9):
                graph.add_edge(i, j, None)
        graph.add_edge(3, 4, None)
        graph.add_edge(4, 5, None)
        cases = {
            (4,): 4 / 7,
            (3, 4, 5): 0.6,
            (0, 8): 0.0,
        }
        for group, expected in cases.items():
            result = rustworkx.graph_group_betweenness_centrality(
                graph, list(group), normalized=True
            )
            self.assertAlmostEqual(result, expected, places=10)
