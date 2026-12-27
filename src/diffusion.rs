use crate::eigen;
use crate::error::{HeatError, Result};
use crate::graph::Graph;
use crate::laplacian::{build_laplacian, mat_vec};

/// Result of a heat diffusion simulation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DiffusionResult {
    /// Temperature at each node over time. `temperatures[t][i]` = temp of node `i` at step `t`.
    pub temperatures: Vec<Vec<f64>>,
    /// Equilibration time estimate: `1 / λ₂` (seconds in diffusion time).
    /// `1 / lambda2`; `None` if the graph never evens out or has one node.
    pub equilibrium_time: Option<f64>,
    /// Ratio of total heat at the end vs. beginning (conservation check).
    /// Final over initial total heat; `None` when the initial total is zero.
    pub conservation_ratio: Option<f64>,
}

/// Forward-Euler simulator for graph heat diffusion `du/dt = -L u`.
/// Most temperatures one run keeps (nodes times steps).
pub const MAX_VALUES: usize = 10_000_000;

/// Forward Euler diffusion.
pub struct DiffusionSimulator {
    graph: Graph,
    dt: f64,
    steps: usize,
}

impl DiffusionSimulator {
    /// Create a new simulator with time step `dt` and total number of `steps`.
    pub fn new(graph: Graph, dt: f64, steps: usize) -> Self {
        Self { graph, dt, steps }
    }

    /// Run the diffusion starting from initial temperatures `u0`.
    pub fn run(&mut self, u0: &[f64]) -> Result<DiffusionResult> {
        let n = self.graph.node_count();
        if u0.len() != n {
            return Err(HeatError::SignalMismatch { len: u0.len(), n });
        }

        if u0.iter().any(|v| !v.is_finite()) {
            return Err(HeatError::BadInput("u0 must be finite"));
        }
        if !(self.dt.is_finite() && self.dt > 0.0) {
            return Err(HeatError::BadInput("dt must be positive"));
        }
        if n == 0 || self.steps >= MAX_VALUES / n {
            return Err(HeatError::BadInput("empty graph or too many steps"));
        }

        let (values, _) = eigen::laplacian_spectrum(&self.graph)?;
        let largest = values[n - 1];
        // At dt = 2 / lambda_max the fastest mode flips sign for ever.
        if largest > 0.0 && self.dt * largest >= 2.0 {
            return Err(HeatError::Unstable {
                dt: self.dt,
                limit: 2.0 / largest,
            });
        }
        let equilibrium_time = if n < 2 {
            None
        } else {
            Some(eigen::lambda2(&self.graph, &values)?)
                .filter(|&l| l > 0.0)
                .map(|l| 1.0 / l)
        };

        let lap = build_laplacian(&self.graph);
        let initial_total: f64 = u0.iter().sum();

        let mut temps = Vec::with_capacity(self.steps + 1);
        let mut u = u0.to_vec();
        temps.push(u.clone());

        for _ in 0..self.steps {
            let lu = mat_vec(&lap, &u);
            u = u.iter().zip(&lu).map(|(u, l)| u - self.dt * l).collect();
            if u.iter().any(|v| !v.is_finite()) {
                return Err(HeatError::BadInput("the temperatures overflow"));
            }
            temps.push(u.clone());
        }

        let final_total: f64 = u.iter().sum();
        let conservation_ratio = Some(final_total / initial_total)
            .filter(|r| initial_total.abs() > 1e-15 && r.is_finite());

        Ok(DiffusionResult {
            temperatures: temps,
            equilibrium_time,
            conservation_ratio,
        })
    }
}
