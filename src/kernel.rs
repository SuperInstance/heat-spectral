use crate::error::{HeatError, Result};
use crate::graph::Graph;
use crate::laplacian::mat_vec;

/// Chebyshev-approximated heat kernel on a graph.
///
/// Computes `exp(-τ L) x` in O(k|E|) where `k` is the approximation order.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HeatKernel {
    pub graph: Graph,
    /// Diffusion time parameter τ.
    pub tau: f64,
    /// Chebyshev approximation order.
    pub order: usize,
}

/// Largest Chebyshev order accepted.
pub const MAX_ORDER: usize = 10_000;

impl HeatKernel {
    pub fn new(graph: Graph, tau: f64, order: usize) -> Result<Self> {
        check(tau, order)?;
        Ok(Self { graph, tau, order })
    }

    /// `exp(-tau L) x` by a Chebyshev polynomial with `order` terms.
    ///
    /// An error when `order` terms would be off by more than about 1e-4 of the
    /// size of `x`.
    pub fn apply(&mut self, x: &[f64]) -> Result<Vec<f64>> {
        check(self.tau, self.order)?;
        let n = self.graph.node_count();
        if x.len() != n {
            return Err(HeatError::SignalMismatch { len: x.len(), n });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(HeatError::BadInput("the signal must be finite"));
        }
        let lap = self.graph.laplacian().to_vec();
        // Gershgorin: no Laplacian eigenvalue exceeds twice the largest degree.
        let bound = 2.0 * (0..n).fold(0.0f64, |m, i| m.max(lap[i][i]));
        if bound == 0.0 || self.tau == 0.0 {
            return Ok(x.to_vec());
        }
        let coeffs = chebyshev_coeffs_exp(self.tau * bound / 2.0, self.order)?;

        // L mapped onto [-1, 1].
        let mapped = |v: &[f64]| -> Vec<f64> {
            mat_vec(&lap, v)
                .iter()
                .zip(v)
                .map(|(lv, v)| 2.0 / bound * lv - v)
                .collect()
        };
        let mut result: Vec<f64> = x.iter().map(|v| coeffs[0] * v).collect();
        let mut previous = x.to_vec();
        let mut current = mapped(x);
        for &c in &coeffs[1..] {
            for (r, t) in result.iter_mut().zip(&current) {
                *r += c * t;
            }
            let next: Vec<f64> = mapped(&current)
                .iter()
                .zip(&previous)
                .map(|(m, p)| 2.0 * m - p)
                .collect();
            previous = std::mem::replace(&mut current, next);
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(HeatError::BadInput("the result overflows"));
        }
        Ok(result)
    }
}

fn check(tau: f64, order: usize) -> Result<()> {
    if !(tau.is_finite() && tau >= 0.0) {
        return Err(HeatError::NegativeTau { tau });
    }
    if order == 0 || order > MAX_ORDER {
        return Err(HeatError::InvalidOrder { order });
    }
    Ok(())
}

/// The first `order` Chebyshev coefficients of `exp(-z (y + 1))` on [-1, 1].
fn chebyshev_coeffs_exp(z: f64, order: usize) -> Result<Vec<f64>> {
    let total = order + 64;
    let samples = 2 * total;
    let angle = |i: usize| (2 * i + 1) as f64 * std::f64::consts::PI / (2 * samples) as f64;
    let values: Vec<f64> = (0..samples)
        .map(|i| (-z * (angle(i).cos() + 1.0)).exp())
        .collect();
    let mut coeffs: Vec<f64> = (0..total)
        .map(|j| {
            let sum: f64 = values
                .iter()
                .enumerate()
                .map(|(i, v)| v * (j as f64 * angle(i)).cos())
                .sum();
            sum * if j == 0 { 1.0 } else { 2.0 } / samples as f64
        })
        .collect();
    let dropped: f64 = coeffs[order..].iter().map(|c| c.abs()).sum();
    // Very large z is not resolved by the samples at all, so refuse it too.
    if dropped > 1e-4 || z > (total * total) as f64 / 16.0 {
        return Err(HeatError::OrderTooSmall { order });
    }
    coeffs.truncate(order);
    Ok(coeffs)
}
