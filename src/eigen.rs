//! Cyclic Jacobi eigen-decomposition of a small symmetric matrix.

use crate::error::{HeatError, Result};

/// Most nodes a dense computation accepts.
pub const MAX_NODES: usize = 1000;

/// Eigenvalues ascending, and `vectors[k]` the unit eigenvector of `values[k]`.
pub(crate) fn symmetric(mat: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = mat.len();
    if mat.iter().flatten().any(|x| !x.is_finite()) {
        return Err(HeatError::BadInput("edge weights overflow"));
    }
    let scale = mat.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
    let unit = if scale > 0.0 { scale } else { 1.0 };
    let mut a: Vec<Vec<f64>> = mat
        .iter()
        .map(|row| row.iter().map(|x| x / unit).collect())
        .collect();
    // v[k] is the k-th eigenvector being built.
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                    let (x, y) = (v[p][k], v[q][k]);
                    v[p][k] = c * x - s * y;
                    v[q][k] = s * x + c * y;
                }
            }
        }
        if !rotated {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
            let values = order.iter().map(|&i| a[i][i] * unit).collect();
            let vectors = order.iter().map(|&i| v[i].clone()).collect();
            return Ok((values, vectors));
        }
    }
    Err(HeatError::NoConvergence)
}

/// Eigen-decomposition of the graph Laplacian.
pub(crate) fn laplacian_spectrum(graph: &crate::graph::Graph) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    symmetric(&crate::laplacian::build_laplacian(graph))
}

/// Second-smallest Laplacian eigenvalue: exactly 0 when the graph is
/// disconnected, an error when it is too small to tell from rounding.
pub(crate) fn lambda2(graph: &crate::graph::Graph, values: &[f64]) -> Result<f64> {
    if !graph.is_connected() {
        return Ok(0.0);
    }
    let largest = values[values.len() - 1];
    if values[1] > 1e-11 * largest {
        Ok(values[1])
    } else {
        Err(HeatError::NoConvergence)
    }
}
