// Licensed under the Apache License, Version 2.0 (the "License"); you may
// not use this file except in compliance with the License. You may obtain
// a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations
// under the License.

use hashbrown::{HashMap, HashSet};
use petgraph::Undirected;
use petgraph::algo::{Measure, astar, min_spanning_tree};
use petgraph::data::Element;
use petgraph::graph::{Graph, IndexType};
use petgraph::visit::{
    EdgeRef, GraphProp, IntoEdgeReferences, IntoNodeIdentifiers, NodeIndexable, Visitable,
};
use std::hash::Hash;

use crate::Result;
use crate::connectivity::connected_components;

type Edge = (usize, usize);

fn canonical(edge: Edge) -> Edge {
    if edge.0 <= edge.1 {
        edge
    } else {
        (edge.1, edge.0)
    }
}

/// Remove the edges that appear twice in an undirected walk, leaving the
/// edges of the cycle it encloses.
fn xor_edges(path: &[usize]) -> Vec<Edge> {
    let edgelist: Vec<Edge> = path.windows(2).map(|w| (w[0], w[1])).collect();
    let mut edgeset: HashSet<Edge> = HashSet::new();
    for &edge in &edgelist {
        if edgeset.contains(&edge) {
            edgeset.remove(&edge);
        } else if edgeset.contains(&(edge.1, edge.0)) {
            edgeset.remove(&(edge.1, edge.0));
        } else {
            edgeset.insert(edge);
        }
    }
    let mut result = Vec::new();
    for &edge in &edgelist {
        if edgeset.contains(&edge) {
            result.push(edge);
            edgeset.remove(&edge);
        } else if edgeset.contains(&(edge.1, edge.0)) {
            result.push((edge.1, edge.0));
            edgeset.remove(&(edge.1, edge.0));
        }
    }
    result
}

/// Find the minimum weight cycle orthogonal to the given chord.
///
/// This follows the lifted-graph construction from de Pina's algorithm, as
/// described in NetworkX's ``minimum_cycle_basis``.
fn min_cycle<K>(
    node_count: usize,
    edges: &[(usize, usize, K)],
    orth: &HashSet<Edge>,
) -> Option<Vec<Edge>>
where
    K: Measure + Copy,
{
    let mut lifted = Graph::<usize, K, Undirected>::with_capacity(node_count * 2, edges.len() * 2);
    let mut copies = Vec::with_capacity(node_count);
    for node in 0..node_count {
        let plain = lifted.add_node(node);
        let raised = lifted.add_node(node);
        copies.push((plain, raised));
    }

    for &(source, target, weight) in edges {
        let (source_plain, source_raised) = copies[source];
        let (target_plain, target_raised) = copies[target];
        if orth.contains(&canonical((source, target))) {
            lifted.add_edge(source_plain, target_raised, weight);
            lifted.add_edge(source_raised, target_plain, weight);
        } else {
            lifted.add_edge(source_plain, target_plain, weight);
            lifted.add_edge(source_raised, target_raised, weight);
        }
    }

    let mut best: Option<(K, Vec<usize>)> = None;
    for &(plain, raised) in &copies {
        if let Some((cost, path)) = astar(
            &lifted,
            plain,
            |finish| finish == raised,
            |edge| *edge.weight(),
            |_| K::default(),
        ) {
            let is_better = match &best {
                Some((best_cost, _)) => cost < *best_cost,
                None => true,
            };
            if is_better {
                let local_path = path.into_iter().map(|node| lifted[node]).collect();
                best = Some((cost, local_path));
            }
        }
    }

    best.map(|(_, path)| xor_edges(&path))
}

fn component_cycle_basis<K>(node_count: usize, edges: &[(usize, usize, K)]) -> Vec<Vec<usize>>
where
    K: Measure + Copy,
{
    let mut subgraph = Graph::<usize, K, Undirected>::with_capacity(node_count, edges.len());
    let nodes: Vec<_> = (0..node_count)
        .map(|node| subgraph.add_node(node))
        .collect();
    for &(source, target, weight) in edges {
        subgraph.add_edge(nodes[source], nodes[target], weight);
    }

    let spanning_tree: HashSet<Edge> = min_spanning_tree(&subgraph)
        .filter_map(|element| match element {
            Element::Edge { source, target, .. } => {
                Some(canonical((source.index(), target.index())))
            }
            _ => None,
        })
        .collect();

    let chords: Vec<Edge> = edges
        .iter()
        .map(|&(source, target, _)| canonical((source, target)))
        .filter(|edge| !spanning_tree.contains(edge))
        .collect();

    let mut orthogonal: Vec<HashSet<Edge>> =
        chords.iter().map(|&chord| HashSet::from([chord])).collect();
    let mut basis = Vec::new();
    while let Some(base) = orthogonal.pop() {
        let Some(cycle_edges) = min_cycle(node_count, edges, &base) else {
            continue;
        };
        basis.push(cycle_edges.iter().map(|&(_, target)| target).collect());
        for orth in orthogonal.iter_mut() {
            let parity = cycle_edges
                .iter()
                .filter(|edge| orth.contains(&canonical(**edge)))
                .count()
                % 2;
            if parity == 1 {
                *orth = orth.symmetric_difference(&base).copied().collect();
            }
        }
    }
    basis
}

/// Return a minimum weight cycle basis for an undirected graph.
///
/// The returned cycles form a basis of the graph's cycle space and minimize
/// the sum of their weights. The node order within each cycle is not
/// guaranteed to follow the cycle; callers should not rely on it.
///
/// The function assumes the graph has no parallel edges (like
/// :func:`cycle_basis`). Self-loops are returned as single-node cycles.
pub fn minimum_cycle_basis<G, F, K, E>(graph: G, mut weight_fn: F) -> Result<Vec<Vec<G::NodeId>>, E>
where
    G: GraphProp<EdgeType = Undirected>
        + IntoEdgeReferences
        + IntoNodeIdentifiers
        + NodeIndexable
        + Visitable
        + petgraph::visit::IntoNeighborsDirected,
    G::NodeId: Eq + Hash + Copy,
    F: FnMut(G::EdgeRef) -> Result<K, E>,
    K: Measure + Copy,
{
    let mut basis = Vec::new();
    for component in connected_components(graph) {
        let mut local_index: HashMap<G::NodeId, usize> = HashMap::new();
        let mut original_nodes: Vec<G::NodeId> = Vec::new();
        for node in graph.node_identifiers() {
            if component.contains(&node) {
                local_index.insert(node, original_nodes.len());
                original_nodes.push(node);
            }
        }

        let mut edges = Vec::new();
        let mut self_loops = Vec::new();
        for edge in graph.edge_references() {
            let (Some(&source), Some(&target)) = (
                local_index.get(&edge.source()),
                local_index.get(&edge.target()),
            ) else {
                continue;
            };
            if source == target {
                self_loops.push(source);
            } else {
                edges.push((source, target, weight_fn(edge)?));
            }
        }

        basis.extend(
            self_loops
                .into_iter()
                .map(|node| vec![original_nodes[node]]),
        );
        for cycle in component_cycle_basis(original_nodes.len(), &edges) {
            basis.push(cycle.into_iter().map(|node| original_nodes[node]).collect());
        }
    }
    Ok(basis)
}

#[cfg(test)]
mod tests {
    use super::minimum_cycle_basis;
    use petgraph::graph::{NodeIndex, UnGraph};
    use std::convert::Infallible;

    fn canonical(mut cycles: Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        for cycle in &mut cycles {
            cycle.sort_unstable();
        }
        cycles.sort();
        cycles
    }

    fn run(graph: &UnGraph<(), f64>) -> Vec<Vec<usize>> {
        minimum_cycle_basis(graph, |edge| Ok::<_, Infallible>(*edge.weight()))
            .unwrap()
            .into_iter()
            .map(|cycle| cycle.into_iter().map(|node| node.index()).collect())
            .collect()
    }

    #[test]
    fn test_single_cycle() {
        let graph = UnGraph::<(), f64>::from_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)]);
        assert_eq!(canonical(run(&graph)), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn test_two_cycles() {
        let graph = UnGraph::<(), f64>::from_edges([
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 0, 1.0),
            (0, 4, 1.0),
            (4, 5, 1.0),
            (5, 3, 1.0),
        ]);
        assert_eq!(
            canonical(run(&graph)),
            vec![vec![0, 1, 2, 3], vec![0, 3, 4, 5]]
        );
    }

    #[test]
    fn test_minimum_weights() {
        // Two possible cycles share an edge; the triangle through the
        // low-weight chord is preferred over the heavier cycle.
        let graph = UnGraph::<(), f64>::from_edges([
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
            (0, 3, 1.0),
            (3, 1, 1.0),
        ]);
        assert_eq!(canonical(run(&graph)), vec![vec![0, 1, 2], vec![0, 1, 3]]);
    }

    #[test]
    fn test_disconnected_components() {
        let graph = UnGraph::<(), f64>::from_edges([
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (5, 3, 1.0),
        ]);
        assert_eq!(canonical(run(&graph)), vec![vec![0, 1, 2], vec![3, 4, 5]]);
    }

    #[test]
    fn test_self_loop() {
        let mut graph = UnGraph::<(), f64>::new_undirected();
        let node = graph.add_node(());
        graph.add_edge(node, node, 1.0);
        assert_eq!(canonical(run(&graph)), vec![vec![0]]);
    }

    #[test]
    fn test_tree_has_no_cycles() {
        let graph = UnGraph::<(), f64>::from_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]);
        assert!(run(&graph).is_empty());
    }

    #[test]
    fn test_stable_graph() {
        let graph = petgraph::stable_graph::StableUnGraph::<(), f64>::from_edges([
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
        ]);
        let result: Vec<Vec<usize>> =
            minimum_cycle_basis(&graph, |edge| Ok::<_, Infallible>(*edge.weight()))
                .unwrap()
                .into_iter()
                .map(|cycle| cycle.into_iter().map(|node| node.index()).collect())
                .collect();
        assert_eq!(canonical(result), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn test_node_index_types() {
        let graph =
            UnGraph::<(), f64>::from_edges([(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]);
        let result =
            minimum_cycle_basis(&graph, |edge| Ok::<_, Infallible>(*edge.weight())).unwrap();
        assert_eq!(result.len(), 1);
        let cycle: Vec<NodeIndex> = result.into_iter().next().unwrap();
        assert_eq!(cycle.len(), 4);
    }
}
