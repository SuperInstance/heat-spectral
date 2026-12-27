#![doc = include_str!("../README.md")]

mod diffusion;
mod eigen;
mod error;
mod fiedler;
mod filter;
mod graph;
mod kernel;
mod laplacian;

pub use diffusion::{DiffusionResult, DiffusionSimulator, MAX_VALUES};
pub use eigen::MAX_NODES;
pub use error::{HeatError, Result};
pub use fiedler::{algebraic_connectivity, fiedler};
pub use filter::{multiscale_filter, spectral_filter};
pub use graph::Graph;
pub use kernel::{HeatKernel, MAX_ORDER};
