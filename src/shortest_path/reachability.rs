// Licensed under the Apache License, Version 2.0 (the "License"); you may
// not use this file except in compliance with the License. You may obtain
// a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use hashbrown::HashMap;
use petgraph::stable_graph::{NodeIndex, StableGraph};
use petgraph::{Direction, EdgeType};
use smallvec::SmallVec;

/// None means the source was invalid. Check the original indices before
/// narrowing them to StableGraph's default u32 index type.
pub(super) fn has_path<N, E, Ty: EdgeType>(
    graph: &StableGraph<N, E, Ty>,
    source: usize,
    target: usize,
    as_undirected: bool,
) -> Option<bool> {
    let start = NodeIndex::from(u32::try_from(source).ok()?);
    if !graph.contains_node(start) {
        return None;
    }
    let Ok(id) = u32::try_from(target) else {
        return Some(false);
    };
    let goal = NodeIndex::from(id);
    if start == goal || !graph.contains_node(goal) {
        return Some(false);
    }

    let neighbors = |node, direction| {
        if as_undirected {
            graph.neighbors_undirected(node)
        } else {
            graph.neighbors_directed(node, direction)
        }
        .peekable()
    };
    let mut cursors = [
        neighbors(start, Direction::Outgoing),
        neighbors(goal, Direction::Incoming),
    ];
    // Avoid initializing visited storage on an empty side or an immediate hit.
    for (cursor, other) in cursors.iter_mut().zip([goal, start]) {
        match cursor.peek() {
            None => return Some(false),
            Some(&v) if v == other => return Some(true),
            _ => {}
        }
    }

    // Stable indices can exceed the live count. Only those indices need a
    // sparse entry. This also avoids a scan over trailing holes for node_bound.
    let mut colors = SmallVec::<[u8; 64]>::from_elem(0, graph.node_count());
    let mut overflow = HashMap::new();
    let mut mark = |node: NodeIndex, color: u8| {
        let slot = colors
            .get_mut(node.index())
            .unwrap_or_else(|| overflow.entry(node).or_insert(0));
        std::mem::replace(slot, color)
    };
    mark(start, 1);
    mark(goal, 2);

    let mut queues = [SmallVec::<[NodeIndex; 16]>::new(), SmallVec::new()];
    let mut heads = [0, 0];
    loop {
        // One iterator poll per side, including exhaustion. A high-degree
        // vertex on either side cannot monopolize the search.
        for (side, direction) in [Direction::Outgoing, Direction::Incoming]
            .into_iter()
            .enumerate()
        {
            let color = side as u8 + 1;
            if let Some(next) = cursors[side].next() {
                match mark(next, color) {
                    0 => queues[side].push(next),
                    old if old != color => return Some(true),
                    _ => {}
                }
            } else if let Some(&node) = queues[side].get(heads[side]) {
                heads[side] += 1;
                cursors[side] = neighbors(node, direction);
            } else {
                return Some(false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::has_path;
    use petgraph::stable_graph::{NodeIndex, StableDiGraph, StableUnGraph};

    #[test]
    fn directed_closure() {
        // Every labelled loopless digraph on four nodes, in both modes.
        for bits in 0..4096 {
            let mut graph = StableDiGraph::new();
            let nodes = [(); 4].map(|_| graph.add_node(()));
            let mut bit = 1;
            for &u in &nodes {
                for &v in &nodes {
                    if u != v {
                        if bits & bit != 0 {
                            graph.add_edge(u, v, ());
                        }
                        bit <<= 1;
                    }
                }
            }
            for undirected in [false, true] {
                let mut paths = [[false; 4]; 4];
                for edge in graph.edge_indices() {
                    let (u, v) = graph.edge_endpoints(edge).unwrap();
                    paths[u.index()][v.index()] = true;
                    if undirected {
                        paths[v.index()][u.index()] = true;
                    }
                }
                for k in 0..4 {
                    for i in 0..4 {
                        for j in 0..4 {
                            if paths[i][k] && paths[k][j] {
                                paths[i][j] = true;
                            }
                        }
                    }
                }
                for (i, row) in paths.iter().enumerate() {
                    for (j, &reachable) in row.iter().enumerate() {
                        assert_eq!(
                            has_path(&graph, i, j, undirected),
                            Some(i != j && reachable),
                            "mask={bits}, source={i}, target={j}, undirected={undirected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_stable_slots() {
        let mut graph = StableUnGraph::<(), ()>::default();
        for _ in 0..256 {
            graph.add_node(());
        }
        for i in 1..250 {
            graph.remove_node(NodeIndex::new(i));
        }
        for (u, v) in [(0, 250), (250, 251), (251, 252), (252, 255)] {
            graph.add_edge(NodeIndex::new(u), NodeIndex::new(v), ());
        }
        assert_eq!(has_path(&graph, 0, 255, false), Some(true));
        assert_eq!(has_path(&graph, 255, 0, false), Some(true));
        assert_eq!(has_path(&graph, 0, 254, false), Some(false));
        assert_eq!(has_path(&graph, 1, 1, false), None);
        assert_eq!(has_path(&graph, 0, 1, false), Some(false));
    }
}
