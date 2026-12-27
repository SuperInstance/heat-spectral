use crate::graph::Graph;

/// Build the unnormalized Laplacian `L = D - A` as a dense matrix.
pub fn build_laplacian(graph: &Graph) -> Vec<Vec<f64>> {
    let n = graph.node_count();
    let mut l = vec![vec![0.0; n]; n];
    for (i, row) in l.iter_mut().enumerate() {
        row[i] = graph.degree(i).unwrap_or(0.0);
        for &(j, w) in graph.neighbors(i).unwrap_or(&[]) {
            row[j] -= w;
        }
    }
    l
}

/// Build the symmetric normalized Laplacian `L_sym = I - D^{-1/2} A D^{-1/2}`.
#[allow(dead_code)]
pub fn build_normalized_laplacian(graph: &Graph) -> Vec<Vec<f64>> {
    graph.normalized_laplacian()
}

/// Sparse matrix-vector multiply `y = M x` for a dense matrix.
pub fn mat_vec(mat: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    mat.iter()
        .map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum())
        .collect()
}
