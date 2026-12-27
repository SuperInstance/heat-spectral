use crate::eigen;
use crate::error::{HeatError, Result};
use crate::graph::Graph;

/// Second-smallest Laplacian eigenvalue and a unit eigenvector for it.
///
/// The value is exactly 0 for a disconnected graph.
pub fn fiedler(graph: &Graph) -> Result<(f64, Vec<f64>)> {
    if graph.node_count() < 2 {
        return Err(HeatError::TooFewNodes);
    }
    let (values, mut vectors) = eigen::laplacian_spectrum(graph)?;
    let lambda2 = eigen::lambda2(graph, &values)?;
    Ok((lambda2, vectors.swap_remove(1)))
}

pub fn algebraic_connectivity(graph: &Graph) -> Result<f64> {
    Ok(fiedler(graph)?.0)
}
