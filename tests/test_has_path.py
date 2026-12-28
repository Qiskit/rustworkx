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

import sys
import unittest

import rustworkx as rx


class TestHasPath(unittest.TestCase):
    def test_validation_order(self):
        for graph_type, direct in (
            (rx.PyGraph, rx.graph_has_path),
            (rx.PyDiGraph, rx.digraph_has_path),
        ):
            g = graph_type()
            g.add_nodes_from([None] * 4)
            g.add_edges_from_no_data([(0, 0), (0, 1), (0, 1), (1, 0)])
            g.remove_node(2)
            for call in (direct, rx.has_path):
                with self.subTest(graph=graph_type, call=call):
                    self.assertIs(call(g, 0, 1), True)
                    self.assertIs(call(g, 0, 0), False)
                    self.assertIs(call(g, 3, 3), False)
                    for bad in (2, 4, sys.maxsize):
                        self.assertIs(call(g, 0, bad), False)
                        message = f'^Node source index "{bad}" out of graph bound$'
                        with self.assertRaisesRegex(IndexError, message):
                            call(g, bad, bad)
                    with self.assertRaises(OverflowError):
                        call(g, -1, 0)
                    with self.assertRaises(TypeError):
                        call(g, 0, None)

    def test_original_slots_in_both_directions(self):
        g = rx.PyDiGraph()
        g.add_nodes_from([None] * 4)
        g.add_edges_from_no_data([(0, 2), (0, 2), (2, 2), (3, 2)])
        g.remove_node(1)
        for call in (rx.digraph_has_path, rx.has_path):
            with self.subTest(call=call):
                self.assertFalse(call(g, 0, 3))
                self.assertTrue(call(g, 0, 3, as_undirected=True))
                self.assertTrue(call(g, 3, 0, as_undirected=True))
                self.assertFalse(call(g, 0, 1, as_undirected=True))
                self.assertFalse(call(g, 2, 2, as_undirected=True))
                with self.assertRaises(IndexError):
                    call(g, 1, 0, as_undirected=True)
        # Removing a missing slot again can clear the historical removal flag.
        g.remove_node_retain_edges(1)
        self.assertTrue(rx.has_path(g, 3, 0, as_undirected=True))
        self.assertFalse(rx.has_path(g, 0, 1, as_undirected=True))
        self.assertEqual(g.add_node(None), 1)
        self.assertFalse(rx.has_path(g, 0, 1, as_undirected=True))
        g.add_edge(1, 3, None)
        self.assertTrue(rx.has_path(g, 0, 1, as_undirected=True))

    @unittest.skipUnless(sys.maxsize > 2**32, "requires 64-bit usize")
    def test_large_source_does_not_alias(self):
        for graph_type in (rx.PyGraph, rx.PyDiGraph):
            g = graph_type()
            g.add_nodes_from([None, None])
            g.add_edge(0, 1, None)
            with self.assertRaisesRegex(IndexError, 'Node source index "4294967296"'):
                rx.has_path(g, 2**32, 1)
            self.assertFalse(rx.has_path(g, 0, 2**32 + 1))
