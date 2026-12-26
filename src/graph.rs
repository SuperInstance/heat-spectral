use crate::eigen::MAX_NODES;
use crate::error::{HeatError, Result};

/// Undirected weighted graph stored as an adjacency list.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "Stored")]
pub struct Graph {
    adj: Vec<Vec<(usize, f64)>>,
    n: usize,
    #[serde(skip)]
    laplacian_cached: Option<Vec<Vec<f64>>>,
}

/// The saved form of a [`Graph`], checked before it becomes one.
#[derive(serde::Deserialize)]
struct Stored {
    adj: Vec<Vec<(usize, f64)>>,
    n: usize,
}

impl TryFrom<Stored> for Graph {
    type Error = HeatError;

    fn try_from(s: Stored) -> Result<Self> {
        if s.adj.len() != s.n {
            return Err(HeatError::BadInput("adjacency length differs from n"));
        }
        let mut graph = Graph::new(s.n)?;
        for (i, list) in s.adj.iter().enumerate() {
            for &(j, w) in list {
                let back = s
                    .adj
                    .get(j)
                    .map_or(0, |l| l.iter().filter(|&&(k, x)| k == i && x == w).count());
                if back != list.iter().filter(|&&(k, x)| k == j && x == w).count() {
                    return Err(HeatError::BadInput("adjacency is not symmetric"));
                }
                if i <= j {
                    graph.add_edge(i, j, w)?;
                }
            }
        }
        Ok(graph)
    }
}

impl Graph {
    /// An edgeless graph on `n` nodes, at most [`MAX_NODES`].
    pub fn new(n: usize) -> Result<Self> {
        if n > MAX_NODES {
            return Err(HeatError::BadInput("too many nodes"));
        }
        Ok(Self {
            adj: vec![Vec::new(); n],
            n,
            laplacian_cached: None,
        })
    }

    /// Whether every node is reachable from every other.
    pub fn is_connected(&self) -> bool {
        let mut seen = vec![false; self.n];
        let mut todo: Vec<usize> = (0..self.n.min(1)).collect();
        while let Some(i) = todo.pop() {
            if !seen[i] {
                seen[i] = true;
                todo.extend(
                    self.adj[i]
                        .iter()
                        .filter(|&&(j, w)| w > 0.0 && !seen[j])
                        .map(|&(j, _)| j),
                );
            }
        }
        seen.iter().all(|&s| s)
    }

    pub fn node_count(&self) -> usize {
        self.n
    }

    /// Number of edges (counting each undirected edge once).
    pub fn edge_count(&self) -> usize {
        let total: usize = self.adj.iter().map(|v| v.len()).sum();
        total / 2
    }

    /// Degree (sum of weights) of node `i`.
    /// Weighted degree, or `None` for a node that does not exist.
    pub fn degree(&self, i: usize) -> Option<f64> {
        Some(self.neighbors(i)?.iter().map(|(_, w)| w).sum())
    }

    /// Add an undirected edge `(i, j)` with weight `w`.  Invalidates the Laplacian cache.
    pub fn add_edge(&mut self, i: usize, j: usize, w: f64) -> Result<()> {
        if i >= self.n || j >= self.n {
            return Err(HeatError::InvalidNode {
                index: i.max(j),
                n: self.n,
            });
        }
        if i == j {
            return Err(HeatError::BadInput("self-loops are not supported"));
        }
        if !(w.is_finite() && w >= 0.0) {
            return Err(HeatError::BadInput("edge weight must be finite and >= 0"));
        }
        self.adj[i].push((j, w));
        self.adj[j].push((i, w));
        self.laplacian_cached = None;
        Ok(())
    }

    /// Remove the undirected edge `(i, j)`.  Returns `true` if an edge existed.
    pub fn remove_edge(&mut self, i: usize, j: usize) -> Result<bool> {
        if i >= self.n || j >= self.n {
            return Err(HeatError::InvalidNode {
                index: i.max(j),
                n: self.n,
            });
        }
        // Every parallel edge between the two goes.
        let before = self.adj[i].len() + self.adj[j].len();
        self.adj[i].retain(|&(v, _)| v != j);
        self.adj[j].retain(|&(v, _)| v != i);
        let removed = before != self.adj[i].len() + self.adj[j].len();
        if removed {
            self.laplacian_cached = None;
        }
        Ok(removed)
    }

    /// Adjacency list reference for node `i`.
    pub fn neighbors(&self, i: usize) -> Option<&[(usize, f64)]> {
        self.adj.get(i).map(Vec::as_slice)
    }

    /// Compute the **unnormalized** Laplacian `L = D - A` (cached).
    pub fn laplacian(&mut self) -> &[Vec<f64>] {
        if self.laplacian_cached.is_none() {
            let n = self.n;
            let mut l = vec![vec![0.0; n]; n];
            for (i, row) in l.iter_mut().enumerate() {
                let deg: f64 = self.adj[i].iter().map(|(_, w)| w).sum();
                row[i] = deg;
                for &(j, w) in &self.adj[i] {
                    row[j] -= w;
                }
            }
            self.laplacian_cached = Some(l);
        }
        self.laplacian_cached.as_ref().unwrap()
    }

    /// Compute the **symmetric normalized** Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`.
    pub fn normalized_laplacian(&self) -> Vec<Vec<f64>> {
        let n = self.n;
        let mut l = vec![vec![0.0; n]; n];
        let inv_sqrt_deg: Vec<f64> = (0..n)
            .map(|i| {
                let d: f64 = self.adj[i].iter().map(|(_, w)| w).sum();
                if d > 0.0 {
                    1.0 / d.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        for i in 0..n {
            // An isolated node has an empty row.
            l[i][i] = if inv_sqrt_deg[i] > 0.0 { 1.0 } else { 0.0 };
            for &(j, w) in &self.adj[i] {
                l[i][j] -= inv_sqrt_deg[i] * w * inv_sqrt_deg[j];
            }
        }
        l
    }

    /// Invalidate the cached Laplacian (called automatically on edge changes).
    pub fn invalidate_cache(&mut self) {
        self.laplacian_cached = None;
    }
}
